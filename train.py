
import torch, logging
import wandb
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, AutoTokenizer
from peft import LoraConfig, get_peft_model
from transformers import TrainingArguments
from datasets import load_dataset
from trl import SFTTrainer

# Disable weights and biases logging
# to prevent data from leaving our self hosted
# github runners
wandb.init(mode="disabled")

logger = logging.getLogger(__name__)

# TODO: String interpolate dataset name from envars
dataset_name = "timdettmers/openassistant-guanaco" ###Human .... ###Assistant
dataset = load_dataset(dataset_name, split="train")


# Load the model
# TODO: String interpolate model name from envars
model_name = "TinyPixel/Llama-2-7B-bf16-sharded"

# TODO: String interpolate bnb config from envars
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    trust_remote_code=True
)
model.config.use_cache = False

# Loading the tokenizer, PEFT & LORA config and the trainer

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

lora_alpha = 16
lora_dropout = 0.2
lora_r = 32

peft_config = LoraConfig(
    lora_alpha=lora_alpha,
    lora_dropout=lora_dropout,
    r=lora_r,
    bias="none",
    task_type="CAUSAL_LM"
)


# Load the trainer

# Here we use the [`SFTTrainer` from TRL library](https://huggingface.co/docs/trl/main/en/sft_trainer) 
# that gives a wrapper around transformers `Trainer` to easily fine-tune models on instruction based 
# datasets using PEFT adapters. Let's first load the training arguments below.

output_dir = "./results"
per_device_train_batch_size = 4
gradient_accumulation_steps = 4
optim = "paged_adamw_32bit"
save_steps = 2
logging_steps = 10
learning_rate = 2e-4
max_grad_norm = 0.3
max_steps = 2
warmup_ratio = 0.03
lr_scheduler_type = "constant"

training_arguments = TrainingArguments(
    output_dir=output_dir,
    per_device_train_batch_size=per_device_train_batch_size,
    gradient_accumulation_steps=gradient_accumulation_steps,
    optim=optim,
    save_steps=save_steps,
    logging_steps=logging_steps,
    learning_rate=learning_rate,
    fp16=True,
    max_grad_norm=max_grad_norm,
    max_steps=max_steps,
    warmup_ratio=warmup_ratio,
    group_by_length=True,
    lr_scheduler_type=lr_scheduler_type,
)

# Initialize the trainer
max_seq_length = 512

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    peft_config=peft_config,
    dataset_text_field="text",
    max_seq_length=max_seq_length,
    tokenizer=tokenizer,
    args=training_arguments,
)
 
for name, module in trainer.model.named_modules():
    if "norm" in name:
        module = module.to(torch.float32)