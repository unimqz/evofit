import argparse
import json
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import lr_scheduler
from torch.autograd import Variable
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, roc_curve,auc,precision_score,recall_score
from math import sqrt
import scipy.stats as stats
import ast
import re

import pathlib
import os, sys
import math
import random
from tqdm import tqdm
from Bio import SeqIO
import itertools
from typing import List, Tuple
import csv

from transformers import PreTrainedTokenizerFast

#import tranception

#from tranception.tranception import config, model_pytorch
#from tranception import get_sinembedding

#import esm
#from esm import get_msaembedding
from sinmsa_model_batch_al_nodown import SinMSA,SinMSA_noself,SinMSA_nocross
from ranking_loss import RankingLoss

dir_path = os.path.dirname(os.path.abspath(__file__))
class SkinDataset(Dataset):
    def __init__(self, sin_file):
        self.sin_data = sin_file

    def __len__(self):
        return len(self.sin_data)

    def __getitem__(self, idx):
        mutant = self.sin_data.iloc[idx, 0]
        sin_seq = self.sin_data.iloc[idx, 1]
        sin_seq = (torch.tensor(sin_seq)).to(torch.float32)
        DMS_score_normalized = self.sin_data.iloc[idx, 2]
        sample = {"mutant": mutant, "embedding": sin_seq, "DMS_score_normalized": DMS_score_normalized}
        return sample

def process_data(sin_seq):
    mutant=sin_seq['mutant'].values
    #sin_embedding=sin_seq['embedding']
    #sin_embedding=(np.array(sin_embedding))
                   #.to_numpy())
    scores = np.array(sin_seq['DMS_score_normalized'].values)
    scores_bin=np.array(sin_seq['DMS_score_bin'].values)
    data_constre = pd.DataFrame({'mutant': mutant, 'DMS_score_normalized': list(scores),'DMS_score_bin': list(scores_bin)})
    return data_constre

def process_msa_data(msa_seq, mutation_locs, flag, MSA_start):
    num = len(mutation_locs)
    msa_embedding_slice = torch.zeros(1,200,32,768)
    if flag==1:
        for i in range(num):
            mutation_loc = mutation_locs[i]
            mutation_loc = int(mutation_loc[1:-1])
            msa = msa_seq.clone()[:, 1:, :]
            seq_len = len(msa[0])
            # print(f"the len of seq:{seq_len}")
            if mutation_loc < 16:
                msa = msa[:, :32]
            elif mutation_loc >= seq_len - 16:
                msa = msa[:, seq_len - 32:, :]
            else:
                msa = msa[:, mutation_loc - 16:mutation_loc + 16, :]
            if i==0:
                msa_embedding_slice=msa.unsqueeze(0)
                #print(f"the embedding odf sin is:{embeddings}")
            else:
                msa_embedding_slice=torch.cat((msa_embedding_slice,msa.unsqueeze(0)),dim=0)

    elif flag==2:
        for i in range(num):
            mutation_loc = mutation_locs[i]
            mutation_loc = int(mutation_loc[1:-1])-int(MSA_start)+1
            msa = msa_seq.clone()[:, 1:, :]
            seq_len = len(msa[0])
            # print(f"the len of seq:{seq_len}")
            if mutation_loc < 16:
                msa = msa[:, :32]
            elif mutation_loc >= seq_len - 16:
                msa = msa[:, seq_len - 32:, :]
            else:
                msa = msa[:, mutation_loc - 16:mutation_loc + 16, :]
            if i == 0:
                msa_embedding_slice = msa.unsqueeze(0)
                # print(f"the embedding odf sin is:{embeddings}")
            else:
                msa_embedding_slice = torch.cat((msa_embedding_slice, msa.unsqueeze(0)), dim=0)
    else:
        for i in range(num):
            #print(mutation_locs[i])
            mutation_loc = mutation_locs[i].split(':')
            max_loc = 0
            min_loc = 5000
            for mut_loc in mutation_loc:
                loc = int(mut_loc[1:-1]) - 1
                if loc >= max_loc:
                    max_loc = loc
                if loc <= min_loc:
                    min_loc = loc
            msa = msa_seq.clone()[:, 1:, :]
            seq_len = len(msa[0])
            mut_len = max_loc - min_loc
            if min_loc >= seq_len - 32:
                seq_begin = seq_len - 32
                seq_end = seq_len
            elif max_loc < 32:
                seq_begin = 0
                seq_end = 32
            else:
                seq_begin = min_loc - (32 - mut_len - 1) // 2
                seq_end = seq_begin + 32
            msa = msa[:,seq_begin:seq_end,:]
            if i == 0:
                msa_embedding_slice = msa.unsqueeze(0)
                # print(f"the embedding odf sin is:{embeddings}")
            else:
                msa_embedding_slice = torch.cat((msa_embedding_slice, msa.unsqueeze(0)), dim=0)
        #print(f"the shape of sing and msa slice is:{sin_embedding_slice.shape} and {msa_embedding_slice.shape}")
    #print(f"the shape of msa is:{np.array(msa_embedding_slice).shape}")
    return msa_embedding_slice
'''def str_to_numpy_array(str_array,msa=False):
    if msa:
        array_list=np.array([])
        for ms in str_array:
            ms = ms.replace('\n', '')
            ms = np.fromstring(ms.strip('[]').replace('[', '').replace(']', ''), dtype=float, sep=' ')
            array_list=np.append(array_list,ms)
        array_list=array_list.reshape(200,-1,768)
    else:
        array_list = str_array.replace('\n', '')
        array_list = np.fromstring(array_list.strip('[]').replace('[', '').replace(']', ''), dtype=float, sep=' ')
        array_list=array_list.reshape(-1,1280)
    #print(array_list.shape)
    return array_list'''


def data_split(full_list, ratio, shuffle=False):
    """
    数据集拆分: 将列表full_list按比例ratio（随机）划分为2个子列表sublist_1与sublist_2
    :param full_list: 数据列表
    :param ratio:     子列表1
    :param shuffle:   子列表2
    :return:
    """
    n_total = len(full_list)
    offset = int(n_total * ratio)
    if n_total == 0 or offset < 1:
        return [], full_list
    if shuffle:
        random.shuffle(full_list)
    sublist_1 = full_list[:offset]
    sublist_2 = full_list[offset:]
    return sublist_1, sublist_2

import pandas as pd
from scipy import stats

def save_label_predictions(true_label, predict_label, true_label_class, predict_label_class, file_name="label_predictions.csv"):
    data = {
        "i": list(range(len(true_label))),
        "true_label": true_label,
        "predict_label": predict_label,
        "true_label_class": true_label_class,
        "predict_label_class": predict_label_class
    }
    df = pd.DataFrame(data)
    df.to_csv(file_name, index=False)
    print(f"Results saved to {file_name}")


def dcg_score(y_true, y_score, k=None):
    order = np.argsort(y_score)[::-1]
    y_true_sorted = np.take(y_true, order[:k])
    gains = 2 ** np.array(y_true_sorted) - 1
    discounts = np.log2(np.arange(2, len(y_true_sorted) + 2))
    return np.sum(gains / discounts)

def ndcg_score(y_true, y_score, k=None):
    dcg = dcg_score(y_true, y_score, k)
    idcg = dcg_score(y_true, y_true, k)
    return dcg / idcg if idcg != 0 else 0.0

def compute_ndcg_for_indices(true_label, predict_label, k=None):
    print(type(true_label), type(predict_label))
    ndcg_10 = ndcg_score(true_label, predict_label, k=k)
    print('**')
    ndcg = ndcg_score(true_label, predict_label)
    return ndcg_10, ndcg



'''def main(batch_size,DMS_reference_file_path,Sin_folder,MSA_folder,output_folder,checkpoint_sinmsa):'''
def main():
    parser = argparse.ArgumentParser(description='sin and msa scoring')

    parser.add_argument('--batch_size', default=1, type=int, help='Batch size for training')

    parser.add_argument('--DMS_reference_file_path', default=None, type=str,help='Path to reference file with list of DMS to score')
    # Single Seq
    parser.add_argument('--Sin_folder', type=str, help='Path to folder that contains all DMS assay datasets')
    # MSA
    parser.add_argument('--MSA_folder', default='.', type=str, help='Path to MSA')
    parser.add_argument('--output_folder', default='.', type=str, help='Path to output')

    # checkpoint
    parser.add_argument('--checkpoint_sinmsa', default='', type=str, help='Path to model when test')
    #parser.add_argument('--train_list', default='', type=str, help='list for train when continue training')
    #parser.add_argument('--valiad_list', default='', type=str, help='list for valiad when continue training')

    args = parser.parse_args()

    print("define the model")
    mlpnodes = int(256 * 32)
    SinMSA_model = SinMSA(768, 512, mlpnodes)

    '''mlpnodes = int(512 * 32)
    SinMSA_model = SinMSA_nocross(768, 512, mlpnodes)'''

    '''mlpnodes = int(512 * 32 * 2)
    SinMSA_model = SinMSA_noself(768, 512, mlpnodes)'''

    model_path='./checkpoints/SinMSA_model/save'+os.sep+args.checkpoint_sinmsa
    '''seed_index_begin=args.checkpoint_sinmsa.index("seed")+4
    seed_index_end = args.checkpoint_sinmsa.index(".")
    seed=args.checkpoint_sinmsa[seed_index_begin:seed_index_end]'''
    '''model_path = './checkpoints/SinMSA_model/107' + os.sep + checkpoint_sinmsa
    seed_index_begin = checkpoint_sinmsa.index("seed") + 4
    seed_index_end = checkpoint_sinmsa.index(".")
    seed = checkpoint_sinmsa[seed_index_begin:seed_index_end]'''
    '''print(f"seed is:{seed}")'''
    model_name=args.checkpoint_sinmsa.split(".")[0]
    SinMSA_model.load_state_dict(torch.load(model_path))
    SinMSA_model.eval()
    print(f'test,model path:{model_path}')
    SinMSA_model = SinMSA_model.to('cpu')
    '''if torch.cuda.is_available():
        print("move model to GPU")
        SinMSA_model=SinMSA_model.to('cuda')'''

    '''param_gradients = SinMSA_model.named_parameters()
    for name, param in param_gradients:
        print('*', name, param.requires_grad, param.grad)'''

    print("************start get the input data!")
    mapping_protein_seq_DMS = pd.read_csv(args.DMS_reference_file_path)
    '''mapping_protein_seq_DMS = pd.read_csv(DMS_reference_file_path)'''
    DMS_ID_list=mapping_protein_seq_DMS['DMS_id']
    Multi_Mutant_list=mapping_protein_seq_DMS['includes_multiple_mutants']
    MSA_start_list=mapping_protein_seq_DMS['MSA_start']
    #test_list=[3, 11, 12, 87, 90, 112, 145, 150, 163, 170, 173, 191,40, 41, 140,42, 68, 79, 115, 137, 201,8, 26, 27, 29, 66, 76, 80, 81, 95, 97, 99, 105, 121, 122, 133, 139, 147, 149, 157, 194, 196, 205,16, 18, 45, 49, 82, 92, 109, 113, 155, 160, 168, 172, 174, 179, 187, 197, 208, 213, 214, 216]
    #test_list=[14, 33, 87, 114, 123, 150, 166,48,68, 111, 137, 201,8, 9, 26, 27, 29, 52, 64, 74, 78, 81, 120, 122, 178, 193, 194,18, 45, 49, 62, 70, 83, 113, 153, 154, 159, 160, 172, 174, 209, 213]
    #test_list = [2, 11, 56, 87, 114, 173, 207,10, 140,42, 58, 68, 211,0, 9, 20, 27, 36, 61, 89, 96, 116, 133, 149, 158, 178, 194, 200,16, 35, 49, 102, 110, 113, 127, 155, 156, 159, 174, 179, 187, 198, 199]
    #test_list=[3,48,70,106,109,168,209]
    #test_list=[0,3,9,16,19,35,36,48,49,56,68,70,87,96,102,106,109,110,113,114,116,125,127,132,133,155,156,158,159,168,171,174,178,179,187,189,194,198,200,209,213]
    #test_list=[88,115,117,118,119,129]
    test_list = [0, 3, 9, 16, 35, 36, 48, 49, 56, 68, 70, 87, 96, 102, 106, 109, 110, 113, 114, 116, 117, 118,
                 119, 127, 129,
                 133, 155, 156, 158, 159, 168, 174, 178, 179, 187, 194, 198, 199, 200, 209]
    #test_list=[88]
    single_list1=[1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17, 20, 21, 22, 23, 24, 25, 26, 27, 29, 30, 32, 33, 36, 38, 39, 40, 41, 42, 43, 48, 49, 52, 53, 54,
                  55, 56, 59, 63, 64, 66, 68, 70, 72, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 87, 88, 89, 90, 91, 94, 95, 96, 97, 98, 99, 101, 105, 106, 111, 112, 113,
                  114, 115, 116, 117, 118, 119, 120, 121, 123, 127, 128, 129, 132, 133, 135, 137, 138, 139, 140, 141, 142, 144, 145, 147, 149, 150, 157, 158, 161, 162, 163,
                  164, 166, 167, 168, 169, 170, 172, 173, 174, 177, 178, 179, 187, 190, 191, 192, 193, 194, 195, 196, 200, 201, 202, 203, 204, 205, 209, 211, 212, 213]
    single_list2=[0,58,86,103,104,130,175,184,185,207]
    test_list.sort()
    print(f"test list:{test_list}")

        #valiad
    test_result=[]
    '''test_rmse_list=[]
    test_p_list=[]
    test_spr_list=[]
    test_auroc_list=[]
    test_top5_list=[]
    test_top10_list=[]
    test_top20_list=[]
    test_top50_list = []'''

    print("test")
    with (torch.no_grad()):
        for i in test_list:
            #define the slice type of single and msa
            if str(Multi_Mutant_list[i])=='True':
                flag=3
            elif i in single_list1:
                flag=1
            else:
                flag=2
            MSA_start = MSA_start_list[i]

            #get data
            print(f"i:{i},data:{DMS_ID_list[i]}")
            sin_file = args.Sin_folder + '/mutant/' + str(DMS_ID_list[i]) + ".csv"
            sin_data = pd.read_csv(sin_file, low_memory=False)
            sin_embed_file = args.Sin_folder + '/np_embedding/' + str(DMS_ID_list[i]) + ".npy"
            sin_embed = np.load(sin_embed_file)
            #print('sequence%%%', sin_embed.shape, sin_embed)

            msa_file = args.MSA_folder + '/np_msa/' + str(DMS_ID_list[i]) + ".npy"
            msa_data = np.load(msa_file)
            msa_data_embeddings = (torch.tensor(msa_data)).to(torch.float32)#.to('cuda')[:200]
            #print('sequence%%%', msa_data_embeddings.shape, msa_data_embeddings)

            '''sin_file = Sin_folder + '/mutant/' + str(DMS_ID_list[i]) + ".csv"
            sin_data = pd.read_csv(sin_file, low_memory=False)
            sin_embed_file = Sin_folder + '/np_embedding/' + str(DMS_ID_list[i]) + ".npy"
            sin_embed = np.load(sin_embed_file)

            msa_file = MSA_folder + os.sep + str(DMS_ID_list[i]) + ".npy"
            msa_data = np.load(msa_file)
            msa_data_embeddings = (torch.tensor(msa_data)).to(torch.float32).to('cuda')[:200]'''

            #slice data for test
            if len(sin_data)%args.batch_size==0:
                test_round = len(sin_data) // args.batch_size
            else:
                test_round = 1+len(sin_data) // args.batch_size
            print(f"round:{test_round}")

            '''if len(sin_data)%batch_size==0:
                test_round = len(sin_data) // batch_size
            else:
                test_round = 1+len(sin_data) // batch_size
            print(f"round:{test_round}")'''

            #test
            predict_label_test = []
            for j in range(test_round):
                #print(f"j:{j}")
                if j<test_round-1:
                    sample_test=sin_data[150*j:150*(j+1)]
                    sin_embeddings=sin_embed[150*j:150*(j+1)]
                else:
                    sample_test=sin_data[150*j:]
                    sin_embeddings = sin_embed[150 * j:]
                sin_embeddings = (torch.tensor(sin_embeddings)).to(torch.float32)#.to('cuda')
                mutation_locs = sample_test['mutant'].values
                msa_embeddings = process_msa_data(msa_data_embeddings, mutation_locs, flag, MSA_start)

                print(f"sin:{sin_embeddings.shape} and msa {msa_embeddings.shape}")
                #predict
                test_results_label = SinMSA_model(sin_embeddings, msa_embeddings)
                test_results_label = test_results_label.contiguous().view(-1)
                test_results_label = test_results_label.detach().cpu().numpy()
                predict_label_test += list(test_results_label)
                del sin_embeddings
                torch.cuda.empty_cache()
            del msa_embeddings
            torch.cuda.empty_cache()

            #sin_data['SinMSA']=predict_label_test

            true_label = sin_data['DMS_score_zscore']
            true_label_class = sin_data['DMS_score_bin']

            #predict_label = sin_data['SinMSA']
            predict_label =predict_label_test
            median_bin = np.median(np.array(predict_label))
            #print(f"中值为:{median_bin}")
            predict_label_class = list(np.where(np.array(predict_label) > median_bin, 1, 0))
            #sin_data['DMS_score_bin_predict_sinmsa'] = predict_label_class

            #sin_data.to_csv('output_score/embedding/sin/mutant' + os.sep + str(DMS_ID_list[i]) + "_result.csv", index=False)

            all_score = sorted(zip(predict_label, predict_label_class, true_label, true_label_class), reverse=True)
            _, top_5_pre, _, top_5_true = zip(*all_score[:5])
            _, top_10_pre, _, top_10_true = zip(*all_score[:10])
            _, top_20_pre, _, top_20_true = zip(*all_score[:20])
            _, top_50_pre, _, top_50_true = zip(*all_score[:50])

            spr = stats.spearmanr(true_label, predict_label)[0]
            fpr, tpr, _ = roc_curve(true_label_class, predict_label)
            auroc = auc(fpr, tpr)

            '''top_5_precision = precision_score(np.array(top_5_true), np.array(top_5_pre))
            top_5_recall = recall_score(np.array(top_5_true), np.array(top_5_pre))
            top_10_precision = precision_score(np.array(top_10_true), np.array(top_10_pre))
            top_10_recall = recall_score(np.array(top_10_true), np.array(top_10_pre))
            top_20_precision = precision_score(np.array(top_20_true), np.array(top_20_pre))
            top_20_recall = recall_score(np.array(top_20_true), np.array(top_20_pre))
            top_50_precision = precision_score(np.array(top_50_true), np.array(top_50_pre))
            top_50_recall = recall_score(np.array(top_50_true), np.array(top_50_pre))

            print(f"spr:{spr},auroc:{auroc}")
            print(f"top 5: precision:{top_5_precision},recall:{top_5_recall}")
            print(f"top 10: precision:{top_10_precision},recall:{top_10_recall}")
            print(f"top 20: precision:{top_20_precision},recall:{top_20_recall}")
            print(f"top 50: precision:{top_50_precision},recall:{top_50_recall}")
            
            test_spr_list.append(spr)
            test_auroc_list.append(auroc)
            test_top5_list.append(top_5_precision)
            test_top10_list.append(top_10_precision)
            test_top20_list.append(top_20_precision)
            test_top50_list.append(top_50_precision)'''

            test_loss = mean_squared_error(true_label, predict_label)
            test_rmse = sqrt(test_loss)
            test_spr = stats.spearmanr(true_label, predict_label)[0]
            test_p = stats.pearsonr(true_label, predict_label)[0]
            fpr,tpr,_=roc_curve(true_label_class,predict_label)
            auroc=auc(fpr,tpr)
            print(f"验证结果rmse:{test_rmse},spr:{test_spr},p:{test_p},auroc:{auroc}")

            '''test_result.append([seed,i,spr,auroc,test_rmse,test_p])'''


            per_file_name='./new_copy_result/'+str(i)+'_'+str(DMS_ID_list[i])+'_predictions.csv'
            save_label_predictions(true_label, predict_label, true_label_class, predict_label_class, per_file_name)
            ndcg_10, ndcg = compute_ndcg_for_indices(true_label, predict_label, k=10)
            test_result.append([ i, spr, auroc, test_rmse, test_p, ndcg_10, ndcg])

            '''test_rmse_list.append(test_rmse)
            #test_spr_list.append(test_spr)
            test_p_list.append(test_p)'''
            #test_auroc_list.append(auroc)
            '''sin_file_result = args.Sin_folder + '/mutant/' + str(DMS_ID_list[i]) + "_sinmsa_result_1031.csv"'''
            #print(sin_data)
            #sin_data.drop('embedding',axis=1)
            '''sin_data['SinMSA']=predict_label
            sin_data['SinMSA_bin']=predict_label_class
            sin_data.to_csv(sin_file_result,index=False)'''

        del sin_data, msa_data, msa_data_embeddings
        torch.cuda.empty_cache()

    df=pd.DataFrame(test_result,columns=['seed','data_id','spr','auroc','rmse','p', 'NDCG_10', 'NDCG'])
    '''df.to_csv('./checkpoints/SinMSA_model/save/test_result_seed'+seed+".csv",index=False)'''
    df.to_csv('./new_copy_result/test_result_seed' + model_name + ".csv", index=False)

    '''print(f"test rmse for each dataset:{test_rmse_list}")
    print(f"test spr for each dataset:{test_spr_list}")
    print(f"test p for each dataset:{test_p_list}")
    print(f"test auroc for each dataset:{test_auroc_list}")'''

    '''df = pd.DataFrame({'index': test_list, 'spr': test_spr_list, 'auroc': test_auroc_list, 'top5': test_top5_list, 'top10': test_top10_list,
                       'top20': test_top20_list, 'top50': test_top50_list})
    df.to_csv('output_score/baselines/sinmsa_performance_2rank8mse_703model_710.csv', index=False)'''

    '''msa_file = args.MSA_folder + os.sep + "HIS7_YEAST_Pokusaeva_2019.npy"
    msa_data = np.load(msa_file)
    msa_data_embeddings = (torch.tensor(msa_data)).to(torch.float32).to('cuda')
    flag=3
    MSA_start=MSA_start_list[73]
    print(f"MSA Start:{MSA_start}")
    for index in range(50):

        sin_file = args.Sin_folder + '/mutant/HIS7_YEAST_Pokusaeva_2019_'+str(index+1)+'_.csv'
        sin_data = pd.read_csv(sin_file, low_memory=False)
        sin_embed_file = args.Sin_folder + '/np_embedding/HIS7_YEAST_Pokusaeva_2019_' + str(index+1) + ".npy"
        sin_embed = np.load(sin_embed_file)
        # true_label_test = []
        predict_label_test = []
        # true_bin_label_test=[]
        if len(sin_data) % args.batch_size == 0:
            test_round = len(sin_data) // args.batch_size
        else:
            test_round = len(sin_data) // args.batch_size + 1

        for j in range(test_round):
            if j < test_round - 1:
                sample_test = sin_data[150 * j:150 * (j + 1)]
                sin_embeddings = sin_embed[150 * j:150 * (j + 1)]
            else:
                sample_test = sin_data[150 * j:]
                sin_embeddings = sin_embed[150 * j:]
            # sin_embeddings = (torch.tensor(sample_test['embedding'])).to(torch.float32)#.to('cuda')
            sin_embeddings = (torch.tensor(sin_embeddings)).to(torch.float32).to('cuda')
            mutation_locs = sample_test['mutant'].values
            msa_embeddings = process_msa_data(msa_data_embeddings, mutation_locs, flag, MSA_start)

            print(f"sin:{sin_embeddings.shape} and msa {msa_embeddings.shape}")

            test_results_label = SinMSA_model(sin_embeddings, msa_embeddings)
            test_results_label = test_results_label.contiguous().view(-1)
            test_results_label = test_results_label.detach().cpu().numpy()

            predict_label_test += list(test_results_label)
            del sin_embeddings
            torch.cuda.empty_cache()
        del msa_embeddings,sin_embed
        torch.cuda.empty_cache()

        sin_data['SinMSA']=predict_label_test
        sin_data.to_csv(args.Sin_folder + '/mutant/HIS7_YEAST_Pokusaeva_2019_'+str(index+1)+'result.csv',index=False)'''

if __name__ == '__main__':
    main()
    '''if len(sys.argv)!=7:
        print("error input")
    else:
        batch_size=int(sys.argv[1])
        DMS_reference_file_path=sys.argv[2]
        Sin_folder=sys.argv[3]
        MSA_folder= sys.argv[4]
        output_folder=sys.argv[5]
        checkpoint_sinmsa=sys.argv[6]
        main(batch_size,DMS_reference_file_path,Sin_folder,MSA_folder,output_folder,checkpoint_sinmsa)'''




