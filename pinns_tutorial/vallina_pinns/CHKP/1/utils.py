import numpy as np
import torch
import torch.nn as nn

model=nn.Sequential(nn.Linear(10,50),nn.ReLU(),nn.Linear(50,1))
#学习率调度器
optimizer=torch.optim.AdamW(model.parameters(),lr=0.001,weight_decay=0.01)
#固定步长衰减
# scheduler=torch.optim.lr_scheduler.StepLR(optimizer=optimizer,step_size=30,gamma=0.1)
scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer=optimizer,mode='min',factor=0.1,patience=10,verbose=True,threshold=1e-4,min_lr=1e-5)

# 训练
'''
for epoch in range(500):
    model.train()
    optimizer.zero_grad()
    output=model(data)
    loss=loss(output,label)
    loss.backward()
    optimizer.step()
    model.eval()
    val_loss=0
    with torch.no_grad():
        output=model(data)
        val_loss+=loss_fun(output,label).item()
    scheduler.step()
    current_lr = optimizer.param_groups[0]['lr']
    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4e}, Val Loss: {val_loss:.4e}, LR: {current_lr:.2e}')
'''

# 梯度裁剪
MAX_GRAD_NORM=1.0
torch.nn.utils.clip_grad_norm_(
    model.parameters(),
    max_norm=MAX_GRAD_NORM,
    norm_type=2.0,
    error_if_nonfinite=False
)
for epoch in range(500):
    optimizer.zero_grad()
    total_loss=loss1+loss2
    total_loss.backward()
    ######################
    torch.nn.utils.clip_grad_norm_(model.parameters(),max_norm=MAX_GRAD_NORM)
    ######################
    optimizer.step()
