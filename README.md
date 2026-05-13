LoRA微调ESM2大模型，提高ESM2对蛋白质pocket序列预测的准确率。  

## LoRA训练记录 
原始模型：esm2_t33_650M_UR50D  
LoRA训练脚本：[train_esm2_lora.py](./train_esm2_lora.py)   
LoRA后的模型checkpoint：[zenodo链接](https://zenodo.org/records/20150512)  
数据集：PocketGen划分的训练测试集crossdocked_pocket10 [zenodo链接](https://zenodo.org/records/10125312)  
GPU：A40(48GB显存)*1 [wandb训练日志](https://wandb.ai/hielena2372-emo/pocket%20generation?nw=nwuserhielena2372)  
<img width="1440" height="779" alt="image" src="https://github.com/user-attachments/assets/505c51e5-0b2b-462a-a47c-3870f5f97c83" />

## pocket序列预测准确率对比
### LoRA时准确率的提升
<img width="815" height="514" alt="image" src="https://github.com/user-attachments/assets/ba3afc18-6bd4-4cc8-801e-a7181595ed77" />

### 结合PocketGen结构预测的表现-e.g.氨基酸预测准确率AAR
PocketGen(ESM2)：0.345984  
PocketGen(ESM2Adapter)：0.389594  <-- PocketGen实现  
PocketGen(ESM2LoRA)：0.412985     <-- 本项目实现  
