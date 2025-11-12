import torch
from datasets import Dataset, load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, pipeline, TrainingArguments
from peft import LoraConfig, PeftModel
from trl import DPOTrainer, DPOConfig


# chat 형식으로 대화
def single_turn_chat(model, tokenizer):
    question = 'Direct Preference Optimization이 뭐야?'

    prompt = f"""<bos><start_of_turn>system
    You are a helpful AI assistant.<end_of_turn>
    <start_of_turn>user
    {question}<end_of_turn>
    <start_of_turn>model
    """

    pipe = pipeline('text-generation', model=model, tokenizer=tokenizer, max_new_tokens=256)
    outputs = pipe(
        prompt,
        do_sample=True,
        temperature=0.2,
        top_k=50,
        top_p=0.95,
        repetition_penalty=1.2,
        add_special_tokens=True,
    )

    print(outputs[0]['generated_text'])
    

def single_turn_chat_template(tokenizer):
    chat = [
    { "role": "user", "content": "서울은 어느 나라의 수도인가?" },
    { "role": "assistant", "content": "서울은 한국의 수도 입니다" },
    { "role": "user", "content": "서울에는 몇명이나 살고 있는가?" },
    ]
    prompt = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)

    print(f'\n{prompt}')
    
    
def chat_func(input, model, tokenizer):
    messages.append({'role': 'user', 'content': input})
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    print('\nprompt:', prompt)
    
    inputs = tokenizer.encode(prompt, add_special_tokens=False, return_tensors='pt')
    outputs = model.generate(input_ids=inputs.to(model.device), max_new_tokens=256)
    decoded_output = tokenizer.decode(outputs[0], skip_special_tokens=False)
    decoded_output = decoded_output.replace('<eos>', "").strip()
    parts = decoded_output.split('<start_of_turn>model')
    last_output = parts[-1]
    print(last_output)
    
    messages.append({'role': 'assistant', 'content': last_output})
    

def generate_prompt(example):
    prompt = example['prompt']
    rejected = example['rejected']
    chosen = example['chosen']
    
    example['prompt'] = f"<bos><start_of_turn>system\n <end_of_turn><start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n"
    example['rejected'] = f"{rejected}<end_of_turn>\n<eos>"
    example['chosen'] = f"{chosen}<end_of_turn>\n<eos>"
    
    return example


if __name__ == "__main__":
    messages = []
    
    # single_turn_chat(model, tokenizer)
    # single_turn_chat_template(tokenizer)
    # chat_func("봄이라 좋구나", model, tokenizer)
    # chat_func("자연의 아름다움을 어떻게 느낄 수 있어?", model, tokenizer)
    # chat_func("서울에서 가기 좋은 공원을 추천해줘", model, tokenizer)
    
    # DPO 데이터셋 로드
    dataset = load_dataset('jondurbin/truthy-dpo-v0.1')
    # chatml 형식으로 변환
    transformed_dataset = dataset.map(generate_prompt)
    # train/test split
    dataset = transformed_dataset['train'].train_test_split(test_size=0.05)
    
    
    # LoRA 학습 파이프라인
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj"],
        task_type="CAUSAL_LM",
    )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16
    )
    
    BASE_MODEL = 'google/gemma-1.1-2b-it'

    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, device_map='auto', quantization_config=bnb_config)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'right'
    
    training_args = DPOConfig(
        output_dir='./outputs',
        max_prompt_length=512,
        max_length=1024,
        eval_strategy='steps',
        do_eval=True,
        optim='paged_adamw_32bit',
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        per_device_eval_batch_size=2,
        logging_steps=100,
        learning_rate=5e-7,
        beta=0.1,
        eval_steps=100,
        num_train_epochs=1,
        save_steps=500,
        warmup_ratio=0.1,
        lr_scheduler_type='cosine',
    )
    
    trainer = DPOTrainer(
        model,
        ref_model=None,
        args=training_args,
        peft_config=lora_config,
        train_dataset=dataset['train'],
        eval_dataset=dataset['test'],
        processing_class=tokenizer,
    )
    
    trainer.train()