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
from models.Multiorder_featuretrajectory_contrastivelearning import MultiModalModel
from torch import optim
from torch.optim import lr_scheduler
from tensorboardX import SummaryWriter
from monai.data import decollate_batch
from pycm import ConfusionMatrix
from monai.metrics import CumulativeAverage, ROCAUCMetric
from monai import transforms
from monai.transforms import Compose, Activations, AsDiscrete
from torchvision import transforms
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
parser.add_argument("--workers", default=2, type=int, help="number of workers")
parser.add_argument("--batch_size", default=2, type=int, help="number of batch size")
parser.add_argument("--save_file_name", default="1900-0101-0000", type=str, help="folder name to save subject")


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
        # create a logging file to store training losses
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

    resNet = MultiModalModel(tabular_continues_idx=tabular_continues_idx,
                             tabular_categorical_idx=tabular_categorical_idx,
                             mri_pretrain_path=mri_pretrain_path,
                             pet_pretrain_path=pet_pretrain_path,
                             tabular_pretrain_path=tabular_pretrain_path).to('cuda')

    optimizer = torch.optim.SGD(params=resNet.parameters(), lr=1e-03, momentum=0.9, weight_decay=1e-3)   
    scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.99)
    logger = Logger(t_dir, 'log.txt')

    post_pred = Compose([Activations(softmax=True)])
    post_label = Compose([AsDiscrete(to_onehot=2)])
    AUC_all = ROCAUCMetric(average='macro')
    AUC_layers = ROCAUCMetric(average='macro')
    AUC_mri = ROCAUCMetric(average='macro')
    AUC_pet = ROCAUCMetric(average='macro')
    AUC_tabular = ROCAUCMetric(average='macro')
    AUC_val_all = ROCAUCMetric(average='macro')
    AUC_val_layers = ROCAUCMetric(average='macro')
    AUC_val_mri = ROCAUCMetric(average='macro')
    AUC_val_pet = ROCAUCMetric(average='macro')
    AUC_val_tabular = ROCAUCMetric(average='macro')

    loss_epoch = CumulativeAverage()
    best_auc_all = 0.0
    best_acc_all = 0.0

    start_time = time.time()
    args.epochs = 100
    for epoch in range(args.epochs):
        resNet.train()
        label_pred_all = []
        label_pred_layers = []        
        label_pred_mri = []
        label_pred_pet = []
        label_pred_tabular = []
        label_real = []   
        loss_epoch.reset()
        AUC_all.reset()
        AUC_layers.reset()      
        AUC_mri.reset()
        AUC_pet.reset()
        AUC_tabular.reset()
        
        for i, (mri_inputs, pet_inputs, tabular, tabular_missing, labels, _) in enumerate(train_dataloader):
            mri_inputs, labels = mri_inputs.to('cuda'), labels.to('cuda')
            pet_inputs = pet_inputs.to('cuda')
            tabular, tabular_missing = tabular.to('cuda'), tabular_missing.to('cuda')
            optimizer.zero_grad()
            criterion = nn.CrossEntropyLoss()

            outputs_all, outputs_mri, outputs_pet, outputs_tabular, \
                feats_mri, feats_pet, feats_tabular, feats_mri1, feats_pet1, feats_tabular1, feats_mri2, feats_pet2, feats_tabular2,\
                  mri_layer2, pet_layer2, mri_layer3, pet_layer3, mri_layer4, pet_layer4, \
                    mri_layer2_avg, pet_layer2_avg, mri_layer3_avg, pet_layer3_avg, mri_layer4_avg, pet_layer4_avg, mri_layer5_avg, pet_layer5_avg, \
                    = resNet(mri_inputs, pet_inputs, tabular, tabular_missing)
            
            cos_labels = create_cos_target(labels, len(labels))

            # FVA
            mri_cl = 0.01 * feats_mri @ feats_pet.T
            pet_cl = 0.01 * feats_tabular @ feats_pet.T

            mri_cl1 = feats_mri1 @ feats_pet1.T
            pet_cl1 = feats_tabular1 @ feats_pet1.T

            mri_cl2 = feats_mri2 @ feats_pet2.T
            pet_cl2 = feats_tabular2 @ feats_pet2.T

            # ZGA
            mri_pet_2_avg = 0.1 * mri_layer2_avg @ pet_layer2_avg.T
            mri_pet_3_avg = 0.1 * mri_layer3_avg @ pet_layer3_avg.T
            mri_pet_4_avg = 0.1 * mri_layer4_avg @ pet_layer4_avg.T
            mri_pet_5_avg = 0.1 * mri_layer5_avg @ pet_layer5_avg.T

            # FPA
            mri_layer2_patches = mri_layer2.permute(1, 0, 2)
            pet_layer2_patches = pet_layer2.permute(1, 0, 2)
            mri_pet_layer2 = torch.bmm(0.01 * mri_layer2_patches, pet_layer2_patches.transpose(1, 2))
            mri_pet_layer2_patch = criterion(mri_pet_layer2, cos_labels.expand(64, -1, -1))
            mri_pet_layer2_patch = mri_pet_layer2_patch.mean()

            mri_layer3_patches = mri_layer3.permute(1, 0, 2)
            pet_layer3_patches = pet_layer3.permute(1, 0, 2)
            mri_pet_layer3 = torch.bmm(0.01 * mri_layer3_patches, pet_layer3_patches.transpose(1, 2))
            mri_pet_layer3_patch = criterion(mri_pet_layer3, cos_labels.expand(64, -1, -1))
            mri_pet_layer3_patch = mri_pet_layer3_patch.mean()            

            mri_layer4_patches = mri_layer4.permute(1, 0, 2)
            pet_layer4_patches = pet_layer4.permute(1, 0, 2)
            mri_pet_layer4= torch.bmm(0.01 * mri_layer4_patches, pet_layer4_patches.transpose(1, 2))
            mri_pet_layer4_patch = criterion(mri_pet_layer4, cos_labels.expand(64, -1, -1))
            mri_pet_layer4_patch = mri_pet_layer4_patch.mean()


            # RSA
            mri_layer2_sim = torch.bmm(0.01 * mri_layer2, mri_layer2.transpose(1, 2))
            pet_layer2_sim = torch.bmm(0.01 * pet_layer2, pet_layer2.transpose(1, 2))
            mri_layer2_flat = mri_layer2_sim.view(mri_layer2_sim.size(0), -1)
            pet_layer2_flat = pet_layer2_sim.view(pet_layer2_sim.size(0), -1)
            mri_pet_layer2_sim = torch.matmul(0.001 * mri_layer2_flat, pet_layer2_flat.transpose(0, 1))

            mri_layer3_sim = torch.bmm(0.01 * mri_layer3, mri_layer3.transpose(1, 2))
            pet_layer3_sim = torch.bmm(0.01 * pet_layer3, pet_layer3.transpose(1, 2))
            mri_layer3_flat = mri_layer3_sim.view(mri_layer3_sim.size(0), -1)
            pet_layer3_flat = pet_layer3_sim.view(pet_layer3_sim.size(0), -1)
            mri_pet_layer3_sim = torch.matmul(0.001 * mri_layer3_flat, pet_layer3_flat.transpose(0, 1))

            mri_layer4_sim = torch.bmm(0.01 * mri_layer4, mri_layer4.transpose(1, 2))
            pet_layer4_sim = torch.bmm(0.01 * pet_layer4, pet_layer4.transpose(1, 2))
            mri_layer4_flat = mri_layer4_sim.view(mri_layer4_sim.size(0), -1)
            pet_layer4_flat = pet_layer4_sim.view(pet_layer4_sim.size(0), -1)
            mri_pet_layer4_sim = torch.matmul(0.001 * mri_layer4_flat, pet_layer4_flat.transpose(0, 1))


            cls_loss = (
                criterion(outputs_mri, labels) + criterion(outputs_pet, labels) + 
                criterion(outputs_tabular, labels) + 1.5 * criterion(outputs_all, labels)
            )
            fva_loss = (
                criterion(mri_cl, cos_labels) + criterion(pet_cl, cos_labels) + 
                criterion(mri_cl1, cos_labels) + criterion(pet_cl1, cos_labels) + 
                criterion(mri_cl2, cos_labels) + criterion(pet_cl2, cos_labels)
            )
            map_align_loss = (
                criterion(mri_pet_2_avg, cos_labels) + criterion(mri_pet_3_avg, cos_labels) + 
                criterion(mri_pet_4_avg, cos_labels) + criterion(mri_pet_5_avg, cos_labels) + 
                criterion(mri_pet_layer2_sim, cos_labels) + criterion(mri_pet_layer3_sim, cos_labels) + 
                criterion(mri_pet_layer4_sim, cos_labels) + mri_pet_layer2_patch +
                mri_pet_layer3_patch + mri_pet_layer4_patch
            )
            loss = cls_loss + 0.1 * fva_loss + 0.15 * map_align_loss

            loss.backward()

            loss_epoch.append(loss)
            optimizer.step()
            label_real += [i for i in decollate_batch(labels)]

            label_pred_all += [post_pred(i).detach().cpu().numpy().argmax() for i in decollate_batch(outputs_all)]
            AUC_all(y_pred=[post_pred(i) for i in decollate_batch(outputs_all)],
                y=[post_label(i) for i in decollate_batch(labels, detach=False)])        

            label_pred_mri += [post_pred(i).detach().cpu().numpy().argmax() for i in decollate_batch(outputs_mri)]
            AUC_mri(y_pred=[post_pred(i) for i in decollate_batch(outputs_mri)],
                y=[post_label(i) for i in decollate_batch(labels, detach=False)])

            label_pred_pet += [post_pred(i).detach().cpu().numpy().argmax() for i in decollate_batch(outputs_pet)]
            AUC_pet(y_pred=[post_pred(i) for i in decollate_batch(outputs_pet)],
                y=[post_label(i) for i in decollate_batch(labels, detach=False)])

            label_pred_tabular += [post_pred(i).detach().cpu().numpy().argmax() for i in decollate_batch(outputs_tabular)]
            AUC_tabular(y_pred=[post_pred(i) for i in decollate_batch(outputs_tabular)],
                y=[post_label(i) for i in decollate_batch(labels, detach=False)])

        elapsed = time.time() - start_time
        elapsed = str(datetime.timedelta(seconds=elapsed))[:-7]
        logger.print_message(f'Epoch {epoch + 1}/{args.epochs} - Elapsed time {elapsed}')

        scheduler.step()
        loss_results = loss_epoch.aggregate()
        cm_train_all = ConfusionMatrix(actual_vector=label_real, predict_vector=label_pred_all)
        cm_train_mri = ConfusionMatrix(actual_vector=label_real, predict_vector=label_pred_mri)
        cm_train_pet = ConfusionMatrix(actual_vector=label_real, predict_vector=label_pred_pet)
        cm_train_tabular = ConfusionMatrix(actual_vector=label_real, predict_vector=label_pred_tabular)
        logger.print_message(f"Epoch :{int(epoch)} ")  
        logger.print_message(f"Trainng    - Loss:{float(loss_results):.4f} "
                             f"ACC:{float(cm_train_all.Overall_ACC):.4f} "
                             f"SEN:{float(list(cm_train_all.TPR.values())[1]):.4f} "
                             f"SPE:{float(list(cm_train_all.TNR.values())[1]):.4f} "
                             f"F1:{float(list(cm_train_all.F1.values())[1]):.4f} "
                             f"AUC:{AUC_all.aggregate():.4f}")              
        logger.print_message(f"Trainng    - Loss:{float(loss_results):.4f} "
                             f"ACC:{float(cm_train_mri.Overall_ACC):.4f} "
                             f"SEN:{float(list(cm_train_mri.TPR.values())[1]):.4f} "
                             f"SPE:{float(list(cm_train_mri.TNR.values())[1]):.4f} "
                             f"F1:{float(list(cm_train_mri.F1.values())[1]):.4f} "
                             f"AUC:{AUC_mri.aggregate():.4f}")
        logger.print_message(f"Trainng    - Loss:{float(loss_results):.4f} "
                             f"ACC:{float(cm_train_pet.Overall_ACC):.4f} "
                             f"SEN:{float(list(cm_train_pet.TPR.values())[1]):.4f} "
                             f"SPE:{float(list(cm_train_pet.TNR.values())[1]):.4f} "
                             f"F1:{float(list(cm_train_pet.F1.values())[1]):.4f} "
                             f"AUC:{AUC_pet.aggregate():.4f}")
        logger.print_message(f"Trainng    - Loss:{float(loss_results):.4f} "
                             f"ACC:{float(cm_train_tabular.Overall_ACC):.4f} "
                             f"SEN:{float(list(cm_train_tabular.TPR.values())[1]):.4f} "
                             f"SPE:{float(list(cm_train_tabular.TNR.values())[1]):.4f} "
                             f"F1:{float(list(cm_train_tabular.F1.values())[1]):.4f} "
                             f"AUC:{AUC_tabular.aggregate():.4f}")
        resNet.eval()  
        AUC_val_all.reset()
        AUC_val_all.reset()
        AUC_val_layers.reset()
        AUC_val_mri.reset()
        AUC_val_pet.reset()
        AUC_val_tabular.reset()
        label_pred_all = []
        label_pred_layers = []
        label_pred_mri = []
        label_pred_pet = []
        label_pred_tabular = []

        label_real = []                  
        with torch.no_grad():
            for batch_idx, (mri_inputs, pet_inputs, tabular, tabular_missing, labels, _) in enumerate(val_dataloader):
                mri_inputs, labels = mri_inputs.to('cuda'), labels.to('cuda')
                pet_inputs = pet_inputs.to('cuda')
                tabular, tabular_missing = tabular.to('cuda'), tabular_missing.to('cuda')
                outputs_all, outputs_mri, outputs_pet, outputs_tabular, \
                    feats_mri, feats_pet, feats_tabular, feats_mri1, feats_pet1, feats_tabular1, feats_mri2, feats_pet2, feats_tabular2,\
                    mri_layer2, pet_layer2, mri_layer3, pet_layer3, mri_layer4, pet_layer4, \
                        mri_layer2_avg, pet_layer2_avg, mri_layer3_avg, pet_layer3_avg, mri_layer4_avg, pet_layer4_avg, mri_layer5_avg, pet_layer5_avg, \
                        = resNet(mri_inputs, pet_inputs, tabular, tabular_missing)

                label_real += [i for i in decollate_batch(labels)]
                label_pred_all += [post_pred(i).detach().cpu().numpy().argmax() for i in decollate_batch(outputs_all)]
                AUC_val_all(y_pred=[post_pred(i) for i in decollate_batch(outputs_all)],
                    y=[post_label(i) for i in decollate_batch(labels, detach=False)])            
                label_pred_mri += [post_pred(i).detach().cpu().numpy().argmax() for i in decollate_batch(outputs_mri)]
                AUC_val_mri(y_pred=[post_pred(i) for i in decollate_batch(outputs_mri)],
                    y=[post_label(i) for i in decollate_batch(labels, detach=False)])
                label_pred_pet += [post_pred(i).detach().cpu().numpy().argmax() for i in decollate_batch(outputs_pet)]
                AUC_val_pet(y_pred=[post_pred(i) for i in decollate_batch(outputs_pet)],
                    y=[post_label(i) for i in decollate_batch(labels, detach=False)])
                label_pred_tabular += [post_pred(i).detach().cpu().numpy().argmax() for i in decollate_batch(outputs_tabular)]
                AUC_val_tabular(y_pred=[post_pred(i) for i in decollate_batch(outputs_tabular)],
                    y=[post_label(i) for i in decollate_batch(labels, detach=False)])    

        cm_val_all = ConfusionMatrix(actual_vector=label_real, predict_vector=label_pred_all)
        cm_val_mri = ConfusionMatrix(actual_vector=label_real, predict_vector=label_pred_mri)
        cm_val_pet = ConfusionMatrix(actual_vector=label_real, predict_vector=label_pred_pet)
        cm_val_tabular = ConfusionMatrix(actual_vector=label_real, predict_vector=label_pred_tabular) 
        logger.print_message(f"Validation    - ACC:{float(cm_val_all.Overall_ACC):.4f} "
                             f"SEN:{float(list(cm_val_all.TPR.values())[1]):.4f} "
                             f"SPE:{float(list(cm_val_all.TNR.values())[1]):.4f} "
                             f"F1:{float(list(cm_val_all.F1.values())[1]):.4f} "
                             f"AUC:{AUC_val_all.aggregate():.4f}"
                             )         
        logger.print_message(f"ACC:{float(cm_val_mri.Overall_ACC):.4f} "
                             f"SEN:{float(list(cm_val_mri.TPR.values())[1]):.4f} "
                             f"SPE:{float(list(cm_val_mri.TNR.values())[1]):.4f} "
                             f"F1:{float(list(cm_val_mri.F1.values())[1]):.4f} "
                             f"AUC:{AUC_val_mri.aggregate():.4f}"
                             )
        logger.print_message(f"ACC:{float(cm_val_pet.Overall_ACC):.4f} "
                             f"SEN:{float(list(cm_val_pet.TPR.values())[1]):.4f} "
                             f"SPE:{float(list(cm_val_pet.TNR.values())[1]):.4f} "
                             f"F1:{float(list(cm_val_pet.F1.values())[1]):.4f} "
                             f"AUC:{AUC_val_pet.aggregate():.4f}"
                             )
        logger.print_message(f"ACC:{float(cm_val_tabular.Overall_ACC):.4f} "
                             f"SEN:{float(list(cm_val_tabular.TPR.values())[1]):.4f} "
                             f"SPE:{float(list(cm_val_tabular.TNR.values())[1]):.4f} "
                             f"F1:{float(list(cm_val_tabular.F1.values())[1]):.4f} "
                             f"AUC:{AUC_val_tabular.aggregate():.4f}"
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
