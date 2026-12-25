from transformers import Trainer,TrainingArguments

def create_training_args(output_dir,train_batch,eval_batch,train_epoches,lr,weight_decay,grad_accum_steps,loss_only,lr_schedular,
                         warmup_steps,fp16,report_to,save_strategy,save_steps,logging_steps,eval_strategy,eval_steps):
    trainig_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=train_batch,
        per_device_eval_batch_size=eval_batch,
        num_train_epochs=train_epoches,
        learning_rate=lr,
        weight_decay=weight_decay,
        gradient_accumulation_steps=grad_accum_steps,
        prediction_loss_only=loss_only,
        lr_scheduler_type=lr_schedular,
        warmup_steps=warmup_steps,
        fp16=fp16,
        report_to=report_to,
        save_strategy=save_strategy,
        save_steps=save_steps,
        logging_steps=logging_steps,
        eval_strategy=eval_strategy,
        eval_steps = eval_steps,
        save_total_limit=1,
        optim="adamw_bnb_8bit",
        ddp_find_unused_parameters=False,
    )
    return trainig_args

def create_trainer(args,model,train_dataset,eval_dataset,data_collator):
    trainer = Trainer(
        args=args,
        model=model,
        train_dataset = train_dataset,
        eval_dataset = eval_dataset,
        data_collator=data_collator
        )
    return trainer