import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, Trainer, TrainingArguments

from utils import LABELS
from model import pick_dtype, quant_config
from prompts import build_messages, render_prompt

# attention layers
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]  


def make_training_items(tok, df, template="classify", role=False):
    items = []
    for text, label in zip(df.text, df.label):
        prompt = render_prompt(tok, build_messages(text, template, role=role))
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tok(LABELS[label], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        items.append({"input_ids": p_ids + a_ids, "labels": [-100] * len(p_ids) + a_ids})
    return items


def collate(batch, pad_id):
    """
    Right-pad a batch. -100 in labels = position ignored by the loss.
    """
    max_len = max(len(b["input_ids"]) for b in batch)
    ids, labels, attn = [], [], []
    for b in batch:
        n = max_len - len(b["input_ids"])
        ids.append(b["input_ids"] + [pad_id] * n)
        labels.append(b["labels"] + [-100] * n)
        attn.append([1] * len(b["input_ids"]) + [0] * n)
    return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labels),
            "attention_mask": torch.tensor(attn)}


def load_for_training(name, rank, alpha, quant4=False, dropout=0.05):
    """
    Load and return either LoRA or QLoRA, and basic information like the 
    number of trainable parameters.
    """
    kw = {"dtype": pick_dtype()}
    if torch.cuda.is_available():
        kw["device_map"] = {"": 0}
    if quant4:
        kw["quantization_config"] = quant_config()
    model = AutoModelForCausalLM.from_pretrained(name, **kw)
    model.config.use_cache = False
    if quant4:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False})
    cfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout,
                     target_modules=TARGET_MODULES, task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    trainable, total = model.get_nb_trainable_parameters()
    return model, {"trainable_params": int(trainable), "total_params": int(total),
                   "trainable_pct": 100 * trainable / total}


def train(model, tok, items, out_dir, epochs=1, lr=2e-4, batch_size=8, grad_accum=2, seed=0,
          max_steps=-1, eval_items=None, eval_steps=50):
    """
    Train the adapter.

    If eval_items is given, the loss on that held-out set is computed
    every eval_steps steps, so we can identify overfitting.

    Returns a tuple of final training loss and list of logged losses.
    """
    dtype = pick_dtype()
    args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=epochs,
        max_steps=max_steps,
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        logging_steps=eval_steps,
        eval_strategy="steps" if eval_items else "no",
        eval_steps=eval_steps,
        per_device_eval_batch_size=batch_size,
        prediction_loss_only=True,  # we only need the loss here, not predictions
        save_strategy="no",
        report_to="none",
        seed=seed,
        bf16=dtype == torch.bfloat16,
        fp16=dtype == torch.float16,
        gradient_checkpointing=torch.cuda.is_available(),  # trades compute for memory
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,
    )
    trainer = Trainer(model=model, args=args, train_dataset=items, eval_dataset=eval_items,
                      data_collator=lambda b: collate(b, tok.pad_token_id))
    result = trainer.train()
    model.save_pretrained(out_dir)  # saves only the adapter (a few MB), not the base model
    tok.save_pretrained(out_dir)
    history = [{k: v for k, v in h.items() if k in ("step", "epoch", "loss", "eval_loss")}
               for h in trainer.state.log_history if "loss" in h or "eval_loss" in h]
    return result.training_loss, history