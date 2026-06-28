# -*- coding: utf-8 -*-
"""
Created on Thu Dec 19 14:50:02 2024

@author: Juntao Wang, Qilie Liu
"""
from kan import KAN, SYMBOLIC_LIB
from kan.utils import ex_round
import torch
import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error
import pickle
import os
import sympy as sp
import shutil
from sklearn.model_selection import KFold
from sklearn.preprocessing import QuantileTransformer
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)

best_q2 = -float('inf')
current_best_file = None
print(torch.get_num_threads())


def kan_train_valid_test(x_train,
                         y_train,
                         x_test,
                         y_test,
                         k_folds,
                         hid_dim,
                         grid=5,
                         k=3,
                         seed=0,
                         opt='LBFGS',
                         steps_ori=30,
                         steps_prune=5,
                         lamb=0.001,
                         lamb_entropy=2.0,
                         lib=list(SYMBOLIC_LIB.keys())):

    
    try:
        device = 'cpu'
        if transform_features:
            qt = QuantileTransformer(output_distribution='uniform', random_state=42, n_quantiles=min(1000, len(x_train)))
            x_train_transform = qt.fit_transform(x_train)
            x_test_transform = qt.transform(x_test)
        else:
            x_train_transform = x_train
            x_test_transform = x_test
        if transform_label:
            qt_y = QuantileTransformer(output_distribution='uniform', random_state=42, n_quantiles=min(1000, len(y_train)))
            y_train_transform = qt_y.fit_transform(y_train)
            y_test_transform = qt_y.transform(y_test)
        else:
            y_train_transform = y_train
            y_test_transform = y_test

        np.savetxt('train_transformed.txt',
                   np.hstack([y_train_transform, x_train_transform]),
                   fmt='%.6f',
                   header='y features')
        np.savetxt('test_transformed.txt',
                   np.hstack([y_test_transform, x_test_transform]),
                   fmt='%.6f',
                   header='y features')


        data = {}
        x_train_torch = torch.from_numpy(x_train_transform).to(device)
        x_test_torch = torch.from_numpy(x_test_transform).to(device)
        y_train_torch = torch.from_numpy(y_train_transform).to(device)
        y_test_torch = torch.from_numpy(y_test_transform).to(device)
        data['train_input'] = x_train_torch
        data['train_label'] = y_train_torch
        data['test_input'] = x_test_torch
        data['test_label'] = y_test_torch

        model = KAN(width=[x_train_torch.size(-1), hid_dim, 1], grid=grid, k=k, seed=seed, device=device)
        model.fit(data, opt=opt, steps=steps_ori, lamb=lamb, lamb_entropy=lamb_entropy)
        model = model.prune(node_th=3e-2)
        model.auto_symbolic(lib=lib, weight_simple=0.0)

        model_r2 = model.copy()
        model_r2.fit(data, opt='LBFGS', steps=steps_prune)
        formula = ex_round(model_r2.symbolic_formula()[0][0], 99)
        if transform_label:
            y_train_pred = model_r2(data['train_input']).detach().cpu().numpy()
            y_train_pred = qt_y.inverse_transform(y_train_pred)
        else:
            y_train_pred = model_r2(data['train_input']).detach().cpu().numpy()
        r2_train = r2_score(y_train, y_train_pred)
        mae_train = mean_absolute_error(y_train, y_train_pred)

        with open('./kan.pickle', 'wb') as fs:
            pickle.dump(formula, fs)

        kf = KFold(n_splits=k_folds, shuffle=True)
        y_pred_all = np.empty([np.size(y_train, 0), 1])
        data_cv = {}
        for train_index, valid_index in kf.split(x_train):
            model_q2 = model.copy()
            x_train_cv = x_train[train_index, :]
            y_train_cv = y_train[train_index, :]
            x_valid_cv = x_train[valid_index, :]
            y_valid_cv = y_train[valid_index, :]
            if transform_features:
                qt_cv = QuantileTransformer(output_distribution='uniform', random_state=42, n_quantiles=min(1000, len(x_train_cv)))
                x_train_cv_transform = qt_cv.fit_transform(x_train_cv)
                x_valid_cv_transform = qt_cv.transform(x_valid_cv)
            else:
                x_train_cv_transform = x_train_cv
                x_valid_cv_transform = x_valid_cv
            if transform_label:
                qt_y_cv = QuantileTransformer(output_distribution='uniform', random_state=42, n_quantiles=min(1000, len(y_train_cv)))
                y_train_cv_transform = qt_y_cv.fit_transform(y_train_cv)
                y_valid_cv_transform = qt_y_cv.transform(y_valid_cv)
            else:
                y_train_cv_transform = y_train_cv
                y_valid_cv_transform = y_valid_cv

            data_cv['train_input'] = torch.from_numpy(x_train_cv_transform).to(device)
            data_cv['train_label'] = torch.from_numpy(y_train_cv_transform).to(device)
            data_cv['test_input'] = torch.from_numpy(x_valid_cv_transform).to(device)
            data_cv['test_label'] = torch.from_numpy(y_valid_cv_transform).to(device)

            model_q2.fit(data_cv, opt='LBFGS', steps=steps_prune)
            if transform_label:
                y_pred_cv = model_q2(data_cv['test_input']).detach().cpu().numpy()
                y_pred_cv = qt_y_cv.inverse_transform(y_pred_cv)
            else:
                y_pred_cv = model_q2(data_cv['test_input']).detach().cpu().numpy()
            y_pred_all[valid_index, :] = y_pred_cv
        q2 = r2_score(y_train, y_pred_all)

        result_output = ''
        result_output += 'Formula: \n'
        modified_formula = denormalize_formula(formula)
        result_output += 'y' + ' = ' + modified_formula + '\n'
        result_output += 'R2_train: ' + '%.4f' % r2_train + '\n'
        result_output += 'MAE_train: ' + '%.4f' % mae_train + '\n'
        result_output += 'Q2_cv: ' + '%.4f' % q2 + '\n'

        os.remove('./copy_temp_cache_data')
        os.remove('./copy_temp_config.yml')
        os.remove('./copy_temp_state')
        shutil.rmtree('./model')

        y_test_pred = np.empty([np.size(x_test, 0), 1])
        for i in range(np.size(data['test_input'], 0)):

            pred = kan_predict(data['test_input'][i:(i + 1), :])
            if transform_label:

                pred_inv = qt_y.inverse_transform(pred.reshape(1, -1))
                y_test_pred[i, :] = pred_inv.flatten()
            else:
                y_test_pred[i, :] = pred.flatten()

        r2_test = r2_score(y_test, y_test_pred)
        mae_test = mean_absolute_error(y_test, y_test_pred)
        result_output += 'R2_test: ' + '%.4f' % r2_test + '\n'
        result_output += 'MAE_test: ' + '%.4f' % mae_test + '\n'



        return result_output, r2_train, mae_train, q2, r2_test, mae_test, y_train_pred, y_test_pred

    except Exception as e:
        print(f"Error occurred: {str(e)}")
        import traceback
        traceback.print_exc()  
        try:
            os.remove('./copy_temp_cache_data')
            os.remove('./copy_temp_config.yml')
            os.remove('./copy_temp_state')
            shutil.rmtree('./model')

        except:
            pass
        return "", -1, -1, -1, -1, -1, None, None


def kan_predict(x):

    x_np = x.cpu().numpy().reshape(1, -1)
    num_features = x_np.shape[1]
    y_pred = np.zeros((1, 1))
    with open('./kan.pickle', 'rb') as fs:
        formula = pickle.load(fs)
    symbol_names = [str(symbol) for symbol in formula.free_symbols]
    subs = {}
    for j in range(num_features):
        symbol_name = f'x_{j + 1}'
        if symbol_name in symbol_names:
            subs[sp.Symbol(symbol_name)] = x_np[0, j]
    y_pred[0, 0] = float(formula.evalf(subs=subs))
    return y_pred


def denormalize_formula(formula):

    modified_formula = str(formula)

    return modified_formula



if __name__ == '__main__':

    train_file = './train.txt'  
    test_file = './test.txt'  
    k_folds = 5  
    transform_features = True
    transform_label = False

    train_data = np.loadtxt(train_file)
    test_data = np.loadtxt(test_file)

    x_train = train_data[:, 1:]
    y_train = train_data[:, :1]
    x_test = test_data[:, 1:]
    y_test = test_data[:, :1]

    if k_folds == 'all':
        k_folds = y_train.shape[0]

    hid_dim = 3
    grid = 5
    k = 3
    steps_ori = 20
    steps_prune = 15
    result_output, r2_train, mae_train, q2, r2_test, mae_test, y_train_pred, y_test_pred = kan_train_valid_test(
        x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test,
        k_folds=k_folds, hid_dim=hid_dim, grid=grid, k=k,
        steps_ori=steps_ori, steps_prune=steps_prune)
    with open('./opt_kan.txt', 'a') as fs:
        fs.write(result_output)
