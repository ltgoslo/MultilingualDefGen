"""Data-parallel (multi-GPU) variant of encoder_decoder_finetuning.py.

Each process owns one full copy of the model on its own GPU. No model
sharding: PEFT LoRA adapters are incompatible with device_map="auto"
placement across several GPUs (adapter weights and activations end up on
different devices).

Launch with one process per allocated GPU (inside the apptainer container):

    python3 -m torch.distributed.run --standalone \\
        --nproc_per_node=$SLURM_GPUS_PER_NODE \\
        encoder_decoder_finetuning.py

Notes:
- The effective batch size is per_device_train_batch_size * nproc *
  gradient_accumulation_steps. Halve --per_device_train_batch_size to keep the
  optimization dynamics of the 1-GPU runs unchanged.
- Only the main process logs to wandb and writes final-epoch/ and log.tsv.
- The final trainer.evaluate() runs on ALL ranks: distributed evaluation uses
  collectives, skipping it on some ranks would deadlock the job.
- If DDP complains about unused parameters, pass --ddp_find_unused_parameters true.
"""
import os
import shutil
from pathlib import Path
import torch
import random

import evaluate
import nltk
import numpy as np
import pandas as pd
from datasets import Dataset
from peft import get_peft_model, prepare_model_for_kbit_training, LoraConfig
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    BitsAndBytesConfig,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    EarlyStoppingCallback,
    IntervalStrategy,
    HfArgumentParser,
    TrainingArguments,
    DataCollatorForSeq2Seq,
)

from arguments.arguments import ModelArguments, DataTrainingArguments, PEFTArguments


def decode(text):
    try:
        return text.encode().decode("unicode_escape")
    except:
        return text


def train(args):
    if args.verbose:
        print("-- Set seed --")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.include_for_metrics = ["loss"]  # to get it from compute_metrics
    args.train_filename = os.path.expanduser(args.train_filename)
    args.dev_filename = os.path.expanduser(args.dev_filename)
    print(args)
    # torchrun sets LOCAL_RANK for every process; plain single-GPU runs leave it unset
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    is_main_process = local_rank == 0
    data_fname = os.path.split(args.train_filename)[-1].split(os.extsep)[0]
    args.tag += data_fname
    output_dir = Path(
        f'{args.output_dir}/{args.model_name_or_path.strip("/").replace("/", "-")}-{args.tag}'
    )

    if args.verbose:
        print("-- Load train dataset --")
    train_dataset = pd.read_csv(args.train_filename, sep="\t").dropna()
    num_train_samples = train_dataset.shape[0]
    train_dataset = Dataset.from_pandas(train_dataset)
    dev_dataset = pd.read_csv(args.dev_filename, sep="\t")
    if "_de." in args.dev_filename:
        dev_dataset = dev_dataset.sample(
            2026, random_state=args.seed, ignore_index=True
        )  # as in Russian, not to waste hours on eval
    dev_dataset = Dataset.from_pandas(dev_dataset)
    num_eval_steps = int(
        num_train_samples / 10
        / (args.per_device_train_batch_size * args.gradient_accumulation_steps)
    * args.num_train_epochs)
    print(f"Evaluation every {num_eval_steps} steps")

    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        logging_strategy=IntervalStrategy.STEPS,
        logging_steps=num_eval_steps,
        eval_strategy=IntervalStrategy.STEPS,
        eval_steps=num_eval_steps,
        save_strategy="best",
        save_steps=num_eval_steps,
        push_to_hub=False,
        report_to="wandb" if is_main_process else "none",  # one wandb run per job
        predict_with_generate=True,
        # no load_best_model_at_end: at the end of trainer.train() it re-loads
        # the best adapter on every rank (see the final-epoch block below).
        # Keep --save_total_limit None/generous, since without
        # load_best_model_at_end the best checkpoint is no longer
        # auto-protected from rotation.
        save_total_limit=args.save_total_limit,
        optim=args.optim,
        metric_for_best_model="eval_loss",
        save_only_model=True,
        generation_max_length=args.max_target_length,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        eval_on_start=True,
        train_sampling_strategy="group_by_length",
    )

    if args.verbose:
        print("-- Load tokenizer --")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path)

    def preprocess_func(data):
        # tokenize each row of inputs and outputs
        model_inputs = tokenizer(
            data[args.context_column],
            truncation=True,
            max_length=args.max_seq_length,
            padding=False,
        )
        try:
            labels = tokenizer(
                data[args.gloss_column],
                truncation=True,
                max_length=args.max_target_length,
                padding=False,
            )
        except TypeError:
            for i, defi in enumerate(data[args.gloss_column]):
                if not isinstance(defi, str):
                    print(i, defi)  # None happened in Russian dbnary
            raise

        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    train_dataset = train_dataset.map(preprocess_func, batched=True)
    eval_dataset = dev_dataset.map(preprocess_func, batched=True)

    if args.verbose:
        print(f"-- Set tuning parameters [model, device, cache] --")
    settings = dict(
        pretrained_model_name_or_path=args.model_name_or_path,
        # one full model copy per process on its own GPU (also required for
        # QLoRA: bitsandbytes quantization); sharding across GPUs with
        # device_map="auto" breaks PEFT adapter placement
        device_map={"": local_rank},
    )

    if args.qlora:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,  # enable 4-bit quantization
            bnb_4bit_use_double_quant=True,  # enables double quantization (speed-up finetuning)
            bnb_4bit_quant_type="nf4",  # specifies the type of 4-bit quantization
            bnb_4bit_compute_dtype=torch.bfloat16,  # specifies the data type for computation
        )
        settings["quantization_config"] = bnb_config

    peft_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q", "v", "k", "o", "wi_0", "wi_1", "wo", "lm_head"],
        bias="none",
        task_type="SEQ_2_SEQ_LM",
    )

    if args.verbose:
        print(f"-- Load base model --")
    base_model = AutoModelForSeq2SeqLM.from_pretrained(**settings)
    if args.verbose:
        print(base_model)
    base_model.config.use_cache = False  # avoid using cache params
    base_model = prepare_model_for_kbit_training(
        base_model,
        # reentrant checkpointing (the default) runs each checkpointed block's
        # backward as a nested autograd.backward(), which makes DDP mark LoRA
        # parameters as ready twice ->
        # "Expected to mark a variable ready only once"
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )  # see: https://huggingface.co/docs/transformers/v4.18.0/en/performance#gradient-checkpointing
    base_model.config.pretraining_tp = (
        1  # info: https://github.com/huggingface/transformers/pull/24906
    )
    model = get_peft_model(base_model, peft_config)

    model.print_trainable_parameters()
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding="longest",
        max_length=max(args.max_seq_length, args.max_target_length),
        pad_to_multiple_of=None,
        return_tensors="pt",
    )
    if args.verbose:
        print(f"-- Set Trainer --")

    def postprocess_text(preds, labels):
        preds = [pred.strip() for pred in preds]
        labels = [label.strip() for label in labels]

        # rougeLSum expects newline after each sentence
        preds = ["\n".join(nltk.sent_tokenize(pred)) for pred in preds]
        labels = ["\n".join(nltk.sent_tokenize(label)) for label in labels]

        return preds, labels

    rouge_scorer = evaluate.load("rouge")

    def compute_metrics(eval_preds):
        preds, labels = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]
        # Replace -100 in the predictions as we can't decode them.
        preds = np.where(preds != -100, preds, tokenizer.pad_token_id)
        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        # Replace -100 in the labels as we can't decode them.
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        # Some simple post-processing
        decoded_preds, decoded_labels = postprocess_text(decoded_preds, decoded_labels)

        rouge_scores = rouge_scorer.compute(
            predictions=decoded_preds,
            references=decoded_labels,
            tokenizer=lambda x: x.split(),
        )
        result = {k: round(v * 100, 4) for k, v in rouge_scores.items()}
        prediction_lens = [
            np.count_nonzero(pred != tokenizer.pad_token_id) for pred in preds
        ]
        result["gen_len"] = np.mean(prediction_lens)
        return result

    # Initialize our Trainer
    trainer = Seq2SeqTrainer(
        model=model,
        data_collator=data_collator,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    print(trainer.data_collator)
    if args.verbose:
        print(f"-- Training is started! --")
    trainer.train()
    # evaluate on ALL ranks: distributed evaluation performs collectives,
    # so it cannot be skipped on the non-main ranks
    trainer.evaluate()
    # write once, from the main process only (the local `model` and `tokenizer`
    # objects always point at the raw PeftModel/tokenizer, never at a
    # DDP-wrapped one)
    if is_main_process:
        # final-epoch = the best checkpoint (same weights load_best_model_at_end
        # would have re-loaded and saved). We deliberately do NOT use
        # load_best_model_at_end: its _load_best_model() runs on every rank and
        # re-loads the best adapter via peft -> safetensors onto cuda:0; on
        # exclusive-process GPUs rank 1 cannot create a context on GPU 0 (held
        # by rank 0) and dies with "CUDA error: CUDA-capable device(s) is/are
        # busy or unavailable", which kills the whole job after
        # training itself already succeeded. A pure file copy needs no CUDA and
        # no cross-rank device access.
        final_dir = str(output_dir) + "/final-epoch"
        best_ckpt = trainer.state.best_model_checkpoint
        if best_ckpt:
            shutil.copytree(
                best_ckpt,
                final_dir,
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns(
                    "trainer_state.json", "training_args.bin"
                ),
            )
        else:  # no eval ever happened -> save current weights
            model.save_pretrained(final_dir)
            tokenizer.save_pretrained(final_dir)
        pd.DataFrame(trainer.state.log_history).to_csv(
            str(output_dir) + "/log.tsv", sep="\t", index=False
        )


if __name__ == "__main__":
    parser = HfArgumentParser(
        (ModelArguments, DataTrainingArguments, TrainingArguments, PEFTArguments)
    )
    parser.add_argument("--qlora", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    train(args)
