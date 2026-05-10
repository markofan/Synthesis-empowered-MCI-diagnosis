import torch
import random
import torch.nn as nn
import torch.nn.functional as F
import argparse
import os
import numpy as np
from munch import Munch
from monai.utils import set_determinism
# from tqdm import tqdm
from datasets import SimpleDataModule
from models.Tabular_augmented_dual_path_synthesis import BrainSynthesisModel
from torch import optim
from torch.optim import lr_scheduler
from tensorboardX import SummaryWriter
from monai.data import decollate_batch
from pycm import ConfusionMatrix
from monai.metrics import CumulativeAverage, ROCAUCMetric
from monai.transforms import Compose, Activations, AsDiscrete
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from monai.metrics import DiceMetric
from monai.losses import DiceCELoss
import time
import datetime

parser = argparse.ArgumentParser(description="data loader for json")
parser.add_argument("--fold_index", default="1", type=str, help="current fold_index")
parser.add_argument("--fold_path", default="./", type=str, help="dataset pdf directory")
parser.add_argument('--output', type=str, default='./output', help='Output folder for both tensorboard and the best model')
parser.add_argument("--workers", default=0, type=int, help="number of workers")
parser.add_argument("--batch_size", default=2, type=int, help="number of batch size")
parser.add_argument("--save_file_name", default="1900-0101-0000", type=str, help="folder name to save subject")
parser.add_argument("--pretrain_path", default="xxx", type=str, help="pretrain path")

def seed_torch(seed):
    random.seed(seed)
    np.random.seed(seed)
    set_determinism(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    # torch.use_deterministic_algorithms(True)

class Logger():
    def __init__(self, log_dir, log_name='log.txt'):
        self.log_name = os.path.join(log_dir, log_name)
        with open(self.log_name, "a") as log_file:
            log_file.write(f'================ {self.log_name} ================\n')

    def print_message(self, msg):
        print(msg, flush=True)
        with open(self.log_name, 'a') as log_file:
            log_file.write('%s\n' % msg)

    def print_message_nocli(self, msg):
        with open(self.log_name, 'a') as log_file:
            log_file.write('%s\n' % msg)

def create_cos_target(indices, samplesize):
    matrix = torch.zeros(samplesize, samplesize).to('cuda')
    equal_elements = indices.unsqueeze(0) == indices.unsqueeze(1)
    matrix += equal_elements.float() * 1

    matrix.fill_diagonal_(1)
    return matrix

def extract_patches(x):
    x = x.unfold(2, 5, 5).unfold(3, 6, 6).unfold(4, 5, 5)  # B, 1, 4, 4, 4, 5, 6, 5
    x = x.contiguous().view(x.size(0), 64, -1)  # B, 64, 150
    return x

def cosine_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return 1 - F.cosine_similarity(x, y, dim=1).mean()

def mse_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(x, y, reduction='mean')

def main():

    seed = 20230329
    seed_torch(seed)

    args = parser.parse_args()
    root_dir = os.path.join(args.output)
    if os.path.exists(root_dir) == False:
        os.makedirs(root_dir, exist_ok=True)
        os.chmod(root_dir, 0o777)

    tensorboard_save_name = "tensorboard_" + args.save_file_name
    t_dir = os.path.join(root_dir, tensorboard_save_name)
    if os.path.exists(t_dir) == False:
        os.makedirs(t_dir, exist_ok=True)
        os.chmod(t_dir, 0o777)
    t_dir = os.path.join(t_dir, args.fold_index)
    if os.path.exists(t_dir) == False:
        os.makedirs(t_dir, exist_ok=True)
        os.chmod(t_dir, 0o777)


    weight_save_name = "weight_" + args.save_file_name
    w_dir = os.path.join(root_dir, weight_save_name)
    if os.path.exists(w_dir) == False:
        os.makedirs(w_dir, exist_ok=True)
        os.chmod(w_dir, 0o777)
    w_dir = os.path.join(w_dir, args.fold_index)
    if os.path.exists(w_dir) == False:
        os.makedirs(w_dir, exist_ok=True)
        os.chmod(w_dir, 0o777) 

    # 创建训练集和测试集的数据集对象和加载器
    feature_list = ["age", "gender", "education", "apoe", 'trailA', 'trailB', 'boston', 'animal',
                'gds', 'npiq_DEL', 'npiq_HALL', 'npiq_AGIT', 'npiq_DEPD', 'npiq_ANX',
                'npiq_ELAT', 'npiq_APA', 'npiq_DISN', 'npiq_IRR', 'npiq_MOT', 'npiq_NITE',
                'npiq_APP', 'faq_BILLS', 'faq_TAXES', 'faq_SHOPPING', 'faq_GAMES', 'faq_STOVE',
                'faq_MEALPREP', 'faq_EVENTS', 'faq_PAYATTN', 'faq_REMDATES', 'faq_TRAVEL',
                'his_CVHATT', 'his_CBSTROKE', 'his_HYPERTEN', 'his_PSYCDIS', 'his_ALCOHOL']

    mri_path = "/xxxx/clinica_pet_t1/Brain/"
    pet_path = "/xxxx/clinica_pet_all/Brain/"
    dm = SimpleDataModule(mri_path, pet_path, args.fold_path, int(args.fold_index) + 1, feature_list, args.batch_size)
    train_dataloader = dm.train_dataloader()
    val_dataloader = dm.val_dataloader()

    args.model = "resnet"
    tabular_continues_idx = [0, 2, 3, 4, 5, 7]
    tabular_categorical_idx = [1, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16,
                            17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
                            27, 28, 29, 30, 31, 32, 33, 34, 35]

    mri_pretrain_path = "xxxxx"
    mri_pretrain_path = os.path.join(mri_pretrain_path, str(args.fold_index), "epoch_" + str(args.fold_index) + ".ckpt")

    pet_pretrain_path = "xxxx"
    pet_pretrain_path = os.path.join(pet_pretrain_path, str(args.fold_index), "epoch_" + str(args.fold_index) + ".ckpt")

    tabular_pretrain_path = "xxxx"
    tabular_pretrain_path = os.path.join(tabular_pretrain_path, str(args.fold_index), "epoch_" + str(args.fold_index) + ".ckpt")

    all_pretrain_path = "xxxx"
    all_pretrain_path = os.path.join(all_pretrain_path, str(args.fold_index), "epoch_best_auc" + str(args.fold_index) + "_all.ckpt")

    resNet = BrainSynthesisModel(tabular_continues_idx=tabular_continues_idx,
                             tabular_categorical_idx=tabular_categorical_idx,
                             mri_pretrain_path=mri_pretrain_path,
                             pet_pretrain_path=pet_pretrain_path,
                             all_pretrain_path=all_pretrain_path,
                             tabular_pretrain_path=tabular_pretrain_path).to('cuda')

    optimizer = torch.optim.SGD(params=resNet.parameters(), lr=1e-03, momentum=0.9, weight_decay=1e-3)   
    scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.99)
    logger = Logger(t_dir, 'log.txt')

    post_pred = Compose([Activations(softmax=True)])
    post_label = Compose([AsDiscrete(to_onehot=2)])

    AUC_all = ROCAUCMetric(average='macro')
    AUC_fmtofc = ROCAUCMetric(average='macro')
    AUC_fctofc = ROCAUCMetric(average='macro')

    AUC_val_all = ROCAUCMetric(average='macro')
    AUC_val_fmtofc = ROCAUCMetric(average='macro')
    AUC_val_fctofc = ROCAUCMetric(average='macro')

    loss_epoch = CumulativeAverage()
    best_auc_all = 0.0
    best_acc_all = 0.0

    start_time = time.time()
    args.epochs = 100
    for epoch in range(args.epochs):
        resNet.train()
        label_pred_all = []
        label_pred_fmtofc = []        
        label_pred_fctofc = []
        label_real = []   

        loss_epoch.reset()
        AUC_all.reset()
        AUC_fmtofc.reset()      
        AUC_fctofc.reset()
        
        for i, (mri_inputs, pet_inputs, tabular, tabular_missing, labels, _) in enumerate(train_dataloader):
            mri_inputs, labels = mri_inputs.to('cuda'), labels.to('cuda')
            pet_inputs = pet_inputs.to('cuda')
            tabular, tabular_missing = tabular.to('cuda'), tabular_missing.to('cuda')
            optimizer.zero_grad()
            criterion = nn.CrossEntropyLoss()

            outputs_all, outputs_pet_fctofc, outputs_pet_fmtofc, \
                fmtofc_pet_layer5, pet_layer5, \
                fctofc_avg, fctofc_fc1, fctofc_fc2, \
                fmtofc_fc1, fmtofc_fc2, \
                pet_avg, pet_fc1, pet_fc2 \
                = resNet(mri_inputs, pet_inputs, tabular, tabular_missing)

            fmtofc_pet_layer5 = fmtofc_pet_layer5.view(fmtofc_pet_layer5.size(0), -1)
            pet_layer5 = pet_layer5.view(pet_layer5.size(0), -1)
            
            cls_loss = (
                criterion(outputs_pet_fctofc, labels) + criterion(outputs_pet_fmtofc, labels) +
                2 * criterion(outputs_all, labels)
            )
            cos_consistency_loss = (
                cosine_loss(fctofc_avg, pet_avg) + cosine_loss(fctofc_fc1, pet_fc1) +
                cosine_loss(fctofc_fc2, pet_fc2) + cosine_loss(fmtofc_pet_layer5, pet_layer5) + 
                cosine_loss(fmtofc_fc1, pet_fc1) + cosine_loss(fmtofc_fc2, pet_fc2) +
                cosine_loss(fctofc_fc1, fmtofc_fc1) + cosine_loss(fctofc_fc2, fmtofc_fc2)
            )
            mse_consistency_loss = (
                mse_loss(fctofc_fc2, pet_fc2) + mse_loss(fmtofc_fc2, pet_fc2) + mse_loss(fctofc_fc2, fmtofc_fc2)
            )
            loss = cls_loss + 0.2 * cos_consistency_loss + 0.2 * mse_consistency_loss

            loss.backward()

            loss_epoch.append(loss)
            optimizer.step()
            label_real += [i for i in decollate_batch(labels)]
            label_pred_all += [post_pred(i).detach().cpu().numpy().argmax() for i in decollate_batch(outputs_all)]
            AUC_all(y_pred=[post_pred(i) for i in decollate_batch(outputs_all)],
                y=[post_label(i) for i in decollate_batch(labels, detach=False)])
            label_pred_fctofc += [post_pred(i).detach().cpu().numpy().argmax() for i in decollate_batch(outputs_pet_fctofc)]
            AUC_fctofc(y_pred=[post_pred(i) for i in decollate_batch(outputs_pet_fctofc)],
                y=[post_label(i) for i in decollate_batch(labels, detach=False)])                
            label_pred_fmtofc += [post_pred(i).detach().cpu().numpy().argmax() for i in decollate_batch(outputs_pet_fmtofc)]
            AUC_fmtofc(y_pred=[post_pred(i) for i in decollate_batch(outputs_pet_fmtofc)],
                y=[post_label(i) for i in decollate_batch(labels, detach=False)])            


        elapsed = time.time() - start_time
        elapsed = str(datetime.timedelta(seconds=elapsed))[:-7]
        logger.print_message(f'Epoch {epoch + 1}/{args.epochs} - Elapsed time {elapsed}')

        scheduler.step()
        loss_results = loss_epoch.aggregate()
        cm_train_all = ConfusionMatrix(actual_vector=label_real, predict_vector=label_pred_all)
        cm_train_fmtofc = ConfusionMatrix(actual_vector=label_real, predict_vector=label_pred_fmtofc)
        cm_train_fctofc = ConfusionMatrix(actual_vector=label_real, predict_vector=label_pred_fctofc)
        logger.print_message(f"Epoch :{int(epoch)} ")  
        logger.print_message(f"Trainng    - Loss:{float(loss_results):.4f} "
                             f"ACC:{float(cm_train_all.Overall_ACC):.4f} "
                             f"SEN:{float(list(cm_train_all.TPR.values())[1]):.4f} "
                             f"SPE:{float(list(cm_train_all.TNR.values())[1]):.4f} "
                             f"F1:{float(list(cm_train_all.F1.values())[1]):.4f} "
                             f"AUC:{AUC_all.aggregate():.4f}")
        logger.print_message(f"Trainng    - Loss:{float(loss_results):.4f} "
                             f"ACC:{float(cm_train_fctofc.Overall_ACC):.4f} "
                             f"SEN:{float(list(cm_train_fctofc.TPR.values())[1]):.4f} "
                             f"SPE:{float(list(cm_train_fctofc.TNR.values())[1]):.4f} "
                             f"F1:{float(list(cm_train_fctofc.F1.values())[1]):.4f} "
                             f"AUC:{AUC_fctofc.aggregate():.4f}")                             
        logger.print_message(f"Trainng    - Loss:{float(loss_results):.4f} "
                             f"ACC:{float(cm_train_fmtofc.Overall_ACC):.4f} "
                             f"SEN:{float(list(cm_train_fmtofc.TPR.values())[1]):.4f} "
                             f"SPE:{float(list(cm_train_fmtofc.TNR.values())[1]):.4f} "
                             f"F1:{float(list(cm_train_fmtofc.F1.values())[1]):.4f} "
                             f"AUC:{AUC_fmtofc.aggregate():.4f}")


        resNet.eval()  
        AUC_val_all.reset()
        AUC_val_fmtofc.reset()
        AUC_val_fctofc.reset()
        label_pred_all = []
        label_pred_fmtofc = []
        label_pred_fctofc = []

        label_real = []                  
        with torch.no_grad():
            for batch_idx, (mri_inputs, pet_inputs, tabular, tabular_missing, labels, _) in enumerate(val_dataloader):
                mri_inputs, labels = mri_inputs.to('cuda'), labels.to('cuda')
                pet_inputs = pet_inputs.to('cuda')
                tabular, tabular_missing = tabular.to('cuda'), tabular_missing.to('cuda')

                outputs_all, outputs_pet_fctofc, outputs_pet_fmtofc, \
                    fmtofc_pet_layer5, pet_layer5, \
                    fctofc_avg, fctofc_fc1, fctofc_fc2, \
                    fmtofc_fc1, fmtofc_fc2, \
                    pet_avg, pet_fc1, pet_fc2 \
                    = resNet(mri_inputs, pet_inputs, tabular, tabular_missing)

                label_real += [i for i in decollate_batch(labels)]
                label_pred_all += [post_pred(i).detach().cpu().numpy().argmax() for i in decollate_batch(outputs_all)]
                AUC_val_all(y_pred=[post_pred(i) for i in decollate_batch(outputs_all)],
                    y=[post_label(i) for i in decollate_batch(labels, detach=False)])
                label_pred_fctofc += [post_pred(i).detach().cpu().numpy().argmax() for i in decollate_batch(outputs_pet_fctofc)]
                AUC_val_fctofc(y_pred=[post_pred(i) for i in decollate_batch(outputs_pet_fctofc)],
                    y=[post_label(i) for i in decollate_batch(labels, detach=False)])                      
                label_pred_fmtofc += [post_pred(i).detach().cpu().numpy().argmax() for i in decollate_batch(outputs_pet_fmtofc)]
                AUC_val_fmtofc(y_pred=[post_pred(i) for i in decollate_batch(outputs_pet_fmtofc)],
                    y=[post_label(i) for i in decollate_batch(labels, detach=False)])

        cm_val_all = ConfusionMatrix(actual_vector=label_real, predict_vector=label_pred_all)
        cm_val_fctofc = ConfusionMatrix(actual_vector=label_real, predict_vector=label_pred_fctofc)
        cm_val_fmtofc = ConfusionMatrix(actual_vector=label_real, predict_vector=label_pred_fmtofc)
   
        logger.print_message(f"Validation    - ACC:{float(cm_val_all.Overall_ACC):.4f} "
                             f"SEN:{float(list(cm_val_all.TPR.values())[1]):.4f} "
                             f"SPE:{float(list(cm_val_all.TNR.values())[1]):.4f} "
                             f"F1:{float(list(cm_val_all.F1.values())[1]):.4f} "
                             f"AUC:{AUC_val_all.aggregate():.4f}"
                             )
        logger.print_message(f"Validation    - ACC:{float(cm_val_fctofc.Overall_ACC):.4f} "
                             f"SEN:{float(list(cm_val_fctofc.TPR.values())[1]):.4f} "
                             f"SPE:{float(list(cm_val_fctofc.TNR.values())[1]):.4f} "
                             f"F1:{float(list(cm_val_fctofc.F1.values())[1]):.4f} "
                             f"AUC:{AUC_val_fctofc.aggregate():.4f}"
                             )                              
        logger.print_message(f"Validation    - ACC:{float(cm_val_fmtofc.Overall_ACC):.4f} "
                             f"SEN:{float(list(cm_val_fmtofc.TPR.values())[1]):.4f} "
                             f"SPE:{float(list(cm_val_fmtofc.TNR.values())[1]):.4f} "
                             f"F1:{float(list(cm_val_fmtofc.F1.values())[1]):.4f} "
                             f"AUC:{AUC_val_fmtofc.aggregate():.4f}"
                             )


        val_auc_value_all = float(AUC_val_all.aggregate())
        f1_all = float(list(cm_val_all.F1.values())[1])
        sen_all = float(list(cm_val_all.TPR.values())[1])
        spe_all = float(list(cm_val_all.TNR.values())[1])
        acc_all = float(cm_val_all.Overall_ACC)

        if val_auc_value_all >= best_auc_all and sen_all !=0 and spe_all != 0:
            print(f'All Model saved AUC !!!')
            best_auc_all = val_auc_value_all
            logger.print_message(f"Epoch best AUC:{int(epoch)} ")
            logger.print_message(f"ACC:{float(cm_val_all.Overall_ACC):.4f} "
                                f"SEN:{float(list(cm_val_all.TPR.values())[1]):.4f} "
                                f"SPE:{float(list(cm_val_all.TNR.values())[1]):.4f} "
                                f"F1:{float(list(cm_val_all.F1.values())[1]):.4f} "
                                f"AUC:{AUC_val_all.aggregate():.4f}"
                                )
            save_name_epoch = os.path.join(w_dir, "epoch_best_auc" + str(args.fold_index) + "_all.ckpt")
            outdict = resNet.state_dict()
            torch.save(outdict, save_name_epoch)

if __name__ == "__main__":
    main()
