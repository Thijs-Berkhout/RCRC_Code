import pandas as pd
import numpy as np
import math
from sklearn.utils import shuffle
from sklearn.cluster import KMeans
from itertools import permutations
from sklearn.model_selection import KFold
from sklearn.inspection import permutation_importance
import itertools
# import time
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.svm import NuSVC
# from sklearn.svm import LinearSVC
import torch
import torch.nn as nn
import torch.optim as optim
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split

## Make a functions that removes columns from a dataframe. 
# Give pathfile, which is the location of the dataframe on your device.
# Also give columns, which is a list with the name of the columns you want to be removed.
def remove_features(df, columns):
    df = df.drop(columns = columns)
    return df
    

## Make a function that only keeps p percent of the data
def little_training_data(df, p):
    df = shuffle(df)
    end = math.ceil(df.shape[0] * (1 - p))
    df.drop(df.tail(end).index,inplace=True)
    return df

## Make a function that takes out certain parts of the data, e.g. all data with
#  setpoints between 100 and 150
# df is the dataframe, feature is the feature that will be split, 
# lower and upper are the minimum and maximum values of the feature that will be taken out
def split_data(df, feature, lower, upper):
    if int(feature) == feature:
        return not_all_setpoints(df, feature)
    df1 = df[df[feature] >= lower]
    df2 = df1[df1[feature] <= upper]
    df3 = df[df[feature] < lower]
    df4 = df[df[feature] > upper]
    df5 = pd.concat([df3, df4])
    return df2, df5


def not_all_setpoints(df, amount):
    block_size = 300000
    selected_size = 25000 * amount
    
    mask = pd.Series(False, index=df.index)

    for start in range(0, df.shape[0], block_size):
        mask |= (df.index >= start + 1) & (df.index <= start + selected_size)
    
    # Split the DataFrame
    df1 = df.loc[mask].copy()
    df2 = df.loc[~mask].copy()
    return df1, df2

def remove_setpoints(df, amount):
    block_size = 25000
    selected_size = amount
    
    mask = pd.Series(False, index=df.index)

    for start in range(0, 12 * 300000, block_size):
        mask |= (df.index >= start + 1) & (df.index <= start + selected_size)
    
    # Split the DataFrame
    df1 = df.loc[mask].copy()
    return df1










def Normalize(df, how):
    assert how in ['minmax', 'meanstd'], 'Normalization not supported'
    if how == 'minmax':
        columns_to_normalize = ['DT__', 'USRC', 'Y_C1', 'Y_rf', 'Y_C2']
        df[columns_to_normalize] = (df[columns_to_normalize] - df[columns_to_normalize].min()) / (df[columns_to_normalize].max() - df[columns_to_normalize].min())
        df[columns_to_normalize] = df[columns_to_normalize].fillna(0)
    elif how == 'meanstd':
        columns_to_normalize = ['DT__', 'USRC', 'Y_C1', 'Y_rf', 'Y_C2']

        df[columns_to_normalize] = (df[columns_to_normalize] - df[columns_to_normalize].mean()) / df[columns_to_normalize].std()
        df[columns_to_normalize] = df[columns_to_normalize].fillna(0)
    return df








## The usefull Kmeans functions

# What clusters correspond to what fault

def Error(prediction, test):
    error = 0
    for i in range(len(prediction)):
        if prediction[i] != test[i]:
            error += 1
    return error

def best_map(prediction, test):
    best_error = 10**100
    best_mapping = None
    fault_amount = max(test) + 1
    for p in permutations(range(fault_amount)):
        mapping = dict(zip(range(fault_amount), p))

        new_prediction = [mapping[value] for value in prediction]
        error = Error(new_prediction, test)
        if error < best_error:
            best_error = error
            best_mapping = mapping
    return best_mapping

def accuracy(prediction, test):
    total = len(prediction)
    right = 0
    for i in range(total):
        if prediction[i] == test[i]:
            right += 1
    return right/total


def best_fit(Groups, prediction, test, fault):
    percentages = [0] * len(Groups)
    # Highest percentage of the groups in the fault
    for i in range(len(Groups)):
        correct = 0
        total = 0
        for j in range(len(prediction)):
            if prediction[j] == Groups[i]:
                if test[j] == fault:
                    correct += 1
                total += 1
        procent = correct/total
        percentages[i] = procent
    best_index = percentages.index(max(percentages))
    best_group = Groups[best_index]
    return best_group

def find_key(dct, value):
    for key in dct:
        if dct[key] == value:
            return key


def best_map_mult(prediction, test, NumGroups):
    # Make a dictionary which will containt what group maps to what fault
    maps = {}
    fault_amount = max(test) + 1
    # For every group, see what fault it falls in the most and assign it to that fault
    for i in range(NumGroups):
        fault_count = [0] * fault_amount
        for j in range(len(prediction)):
            if prediction[j] == i:
                fault_count[test[j]] += 1
        most_fault = fault_count.index(max(fault_count))
        maps[i] = most_fault
      
    ## This dictionary counts how many groups map to each fault
    count_dict = {}
    for i in range(fault_amount):
        count_dict[i] = 0
    
    for key in maps:
        count_dict[maps[key]] += 1
        
    ## Make it so that every fault has a group
    for fault in count_dict:
        if count_dict[fault] == 0:
            # Make list of possible groups to go to this fault
            possibilities = []
            for i in range(NumGroups):
                fault_of_group = maps[i]
                if count_dict[fault_of_group] > 1:
                    possibilities.append(i)
            # Out of all possibilities, select the best one using the helper function.
            best_group = best_fit(possibilities, prediction, test, fault)
            # Add that connection to the map and delete the old one
            del maps[best_group]
            maps[best_group] = fault
            count_dict[fault] += 1
            count_dict[fault_of_group] -= 1  
        
    return maps
        
def GridKM(Xtrain, ytrain):
    params = {
        "n_clusters": [300, 500, 800, 1000, 1400, 2000],
        "init": ['random'],
        "n_init": [1000]
    }


    kf = KFold(n_splits=5, shuffle=True, random_state=67838)

    # Generate all parameter combinations
    param_combinations = itertools.product(
        params["n_clusters"],
        params["init"],
        params["n_init"]
    )

    best_acc = 0
    best_params = None
    for n_clusters, init, n_init in param_combinations:
        print(n_clusters)
        fold_scores = []

        for train_idx, val_idx in kf.split(Xtrain):
            X_train = Xtrain[train_idx]
            X_val = Xtrain[val_idx]

            y_train = ytrain[train_idx]
            y_val = ytrain[val_idx]

            # Create model
            kmeans = KMeans(
                n_clusters=n_clusters,
                init=init,
                n_init=n_init,
                random_state=987983
            )
            
            # Fit on training data
            kmeans.fit(X_train)

            # Predict clusters for validation data
            y_pred = kmeans.predict(X_val)
            train_pred = kmeans.predict(X_train)

            # Swap for the most likely labels
            if n_clusters == y_train.shape[0]:
                mapping = best_map(train_pred, y_train)
            else:
                mapping = best_map_mult(train_pred, y_train, n_clusters)
            y_pred = [mapping[value] for value in y_pred]

            # Your accuracy function
            score = accuracy(y_pred, y_val)

            fold_scores.append(score)

        # Average performance across 5 folds
        mean_score = np.mean(fold_scores)
        if mean_score > best_acc:
            best_acc = mean_score
            best_params = n_clusters, init, n_init
    return best_acc, best_params

#best_acc, best_params = Grid(X_train, y_train)
#best_acc, best_params = 0.99, [15, 'random', 1000]


# Make the best K-Means model
def makeKmeans(best_params, X_train):
    kmeans = KMeans(n_clusters = best_params[0], random_state = 987983, init = best_params[1], n_init = best_params[2])

    kmeans.fit(X_train)
    return kmeans
    
#kmeans = makeKmeans(best_params)

def kmeansMapping(kmeans, X_test, X_train, y_test, y_train, best_params, y_names):
    y_pred = kmeans.predict(X_test)
    train_pred = kmeans.predict(X_train)

    if best_params[0] == len(y_names):
        mapping = best_map(train_pred, y_train)
    else: 
        #print(len(train_pred), len(y_train))
        mapping = best_map_mult(train_pred, y_train, best_params[0])
    #print(mapping)
    y_pred = [mapping[value] for value in y_pred]
    
    #print(y_pred[:100])
    #print(y_test[:100])
    #print(accuracy(y_pred, y_test))
    return y_pred, mapping
#kmeans.score(X_test, y_test)


def accuracies(y_pred, y_test, y_names):
    errors = []
    totals = []
    for i in range(len(y_names)):
        error = 0
        total = 0
        for j in range(len(y_test)):
            if y_test[j] == i:
                if y_pred[j] != i:
                    error += 1
                total += 1
        errors.append(error)
        totals.append(total)
        
    accuracies = []
    for i in range(len(y_names)):
        if totals[i] != 0:
            accuracies.append(1 - errors[i]/totals[i])
        else:
            accuracies.append('N.V.T.')
    
        
    tot_acc = 0
    for i in range(len(totals)):
        if totals[i] != 0:
            tot_acc += totals[i] * accuracies[i]
    tot_acc = tot_acc / sum(totals)
    
    print("Total accuracy: ")
    print(tot_acc)
        
    print("Percentage that error occurred and was correctly classified: ")
    print(accuracies)
    #print(totals)
    
    errors = []
    totals = []
    for i in range(len(y_names)):
        error = 0
        total = 0
        for j in range(len(y_test)):
            if y_pred[j] == i:
                if y_test[j] != i:
                    error += 1
                total += 1
        errors.append(error)
        totals.append(total)
        
    accuracies = []
    for i in range(len(y_names)):
        if totals[i] == 0:
            accuracies.append('N.V.T.')
        else:
            accuracies.append(1 - errors[i]/totals[i])
    
    print("Percentage the predicted error occurred: ")
    print(accuracies)


def rel_imp(model, X_test, y_test, X_names):
    result = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42)
    importance = result.importances_mean
    rel_importance = importance/sum(importance)
    
    feature_importance = pd.DataFrame({"Feature": X_names, "Importance": importance, "Relative Importance": rel_importance}).sort_values("Importance", ascending=False)
    print(feature_importance)







## Random forest code

def GridRF(X_train, y_train):
    rf = RandomForestClassifier(random_state = None)
    
    params = {
        "criterion": ['gini', 'entropy'],
        "n_estimators": [100, 300, 1000, 3000],
        "min_samples_split": [2, 5, 10, 30]
    }
    
    grid = GridSearchCV(
        rf,
        params,
        cv=5,
        scoring="accuracy"
    )
    
    grid.fit(X_train, y_train)
    
    best_criterion = grid.best_params_['criterion']
    best_n_estimators = grid.best_params_['n_estimators']
    best_min_samples_split = grid.best_params_['min_samples_split']
    #best_criterion = 'gini'
    #print(grid.best_params_)
    #print(grid.best_score_)
    #print(grid.score(X_test, y_test))
    return best_criterion, best_n_estimators, best_min_samples_split

def makeRF(X_train, y_train, best_criterion = 'entropy'):
    # Instantiate model with 1000 decision trees
    
    rf = RandomForestClassifier(n_estimators = 100, criterion=best_criterion, random_state = None)
    
    # Train the model on training data
    
    rf.fit(X_train, y_train)
    return rf


def RFproba(rf, X_test):
    y_proba = rf.predict_proba(X_test)
    #y_proba = np.array([row for row in np.array([arr[:, 1] for arr in y_proba]).T])
    return y_proba










## Gaussian process classifier

def GridGPC(Xtrain, ytrain):
    params = {
        "multi_class": ['one_vs_rest', 'one_vs_one' ],
        "max_iter_predict": [10, 30, 100, 300, 1000]
    }


    #kf = KFold(n_splits=5, shuffle=True, random_state=67838)

    # Generate all parameter combinations
    param_combinations = itertools.product(
        params["multi_class"],
        params["max_iter_predict"]
    )

    best_acc = 0
    best_params = None
    for multi_class, max_iter_predict in param_combinations:
        print(multi_class)
        
        size = len(Xtrain)
        tsize = round(0.8 * size)
        
        X_train = Xtrain[:tsize]
        X_val = Xtrain[tsize:]

        y_train = ytrain[:tsize]
        y_val = ytrain[tsize:]

            
        # Create model
        gpc = GaussianProcessClassifier()
                        
        # Fit on training data
        gpc.fit(X_train, y_train)

        # Your accuracy function
        score = gpc.score(X_val, y_val)



        # Average performance across 5 folds
        
        if score > best_acc:
            best_acc = score
            best_params = multi_class, max_iter_predict
    return best_acc, best_params

#best_acc, best_params = Grid(X_train, y_train)
#best_acc, best_params = 0.93, ['one_vs_rest', 100]

def makeGPC(best_params, X_train, y_train):
    gpc = GaussianProcessClassifier(multi_class = best_params[0])
    gpc.fit(X_train, y_train)
    return gpc


def GPC_proba(model, X_test):
    y_proba = model.predict_proba(X_test)
    return y_proba











## KNN

## kmeans.predict(point) gives the clusters that it is in
# mapping(^) gives the fault it belongs to

# Make function that gives the estimated probability that a point is in a certain group. 
# Look at the n closest points only. (Now 5 percent of the closest points)

## Can also be done by looking at the closest points, instead of the closest clusters

def proba(point, c, prob_type, prob_const, X_train, y_train, y_names):
    probalist = [0] * len(y_names)
    
    n_closest_points = math.ceil(X_train.shape[0] * c)
    closest_points = []
    for i in range(X_train.shape[0]):
        dist = np.sqrt(np.sum((point - X_train[i])**2))
        closest_points.append((dist, y_train[i]))
    closest_points.sort(key = lambda tup: tup[0]) ## Sorts according to the first element
    closest_points = closest_points[:n_closest_points]
    
    for i in range(len(closest_points)):
        if prob_type == 'polynomial':
            probalist[closest_points[i][1]] += 1/(((closest_points[i][0] + 0.00001))**prob_const) ## Scale by cluster size?
        else:
            probalist[closest_points[i][1]] += prob_const**(-closest_points[i][0])
        
    probalist = probalist/sum(probalist)
    
    return probalist

def probas(lst, X_train, y_train, y_names, c = 0.05, prob_type = 'polynomial', prob_const = 2):
    assert prob_type in ['polynomial', 'exponential'], 'Unsupported probability function'
    proba_lst = []
    for i in range(len(lst)):
        proba_lst.append(proba(lst[i], c, prob_type, prob_const, X_train, y_train, y_names))
    return np.array(proba_lst)




def GridKNN(Xtrain, ytrain, y_names):
    params = {
        "c": [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1],
        "prob_type": ['polynomial', 'exponential'],
        "prob_const": [1, 1.5, 2, 2.5, 3]
    }

    # Generate all parameter combinations
    param_combinations = itertools.product(
        params["c"],
        params["prob_type"],
        params["prob_const"]
    )

    best_acc = 0
    best_params = None
    for c, prob_type, prob_const in param_combinations:
        print(c, prob_type, prob_const)
        
        size = len(Xtrain)
        tsize = round(0.8 * size)
        
        X_train = Xtrain[:tsize]
        X_val = Xtrain[tsize:]

        y_train = ytrain[:tsize]
        y_val = ytrain[tsize:]
        
        # Create model
        y_proba = probas(X_val, X_train, y_train, y_names, c, prob_type, prob_const)
        y_pred = np.argmax(y_proba, axis = 1)

        # Your accuracy function
        score = accuracy(y_pred, y_val)

        if score > best_acc:
            best_acc = score
            best_params = c, prob_type, prob_const
    return best_acc, best_params

#best_acc, best_params = Grid(X_train, y_train)
#best_acc, best_params = 0.995, [0.001, 'polynomial', 0]




## Logistic Regression

def GridCLF(X_train, y_train):
    clf = LogisticRegression(random_state=None, penalty = 'l2', tol = 1e-10, max_iter = 1000)
    
    params = {
        "penalty": ['none', 'l2'],
        "C": [1e-3, 1e-2, 1e-1, 1, 1e1, 1e2, 1e3],
        "solver": ['lbfgs', 'newton-cg', 'sag', 'saga']
    }
    
    grid = GridSearchCV(
        clf,
        params,
        cv=5,
        scoring="accuracy"
    )
    
    grid.fit(X_train, y_train)
    best_penalty, best_C, best_solver = grid.best_params_['penalty'], grid.best_params_['C'], grid.best_params_['solver']
    return [best_penalty, best_C, best_solver]
    #print(grid.best_params_)
    #print(grid.best_score_)
    #print(grid.score(X_test, y_test))



def makeCLF(best_params, X_train, y_train):
    clf = LogisticRegression(random_state=None, penalty = best_params[0], tol = 1e-10, max_iter = 1000, C = best_params[1], solver = best_params[2])

    clf.fit(X_train, y_train)
    return clf


def CLF_proba(model, X_test):
    y_proba = model.predict_proba(X_test)
    return y_proba








## SVM

def GridSVM(Xtrain, ytrain):
    nulist = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3]
    params = {
        "decision_function_shape": ['ovo', 'ovr'],
        "class_weight": ['balanced', None],
        "nu": nulist,
        "Sclass": ['SVC', 'NuSVC'],
    }


    kf = KFold(n_splits=5, shuffle=True, random_state=67838)


    # Generate all parameter combinations
    param_combinations = itertools.product(
        params["decision_function_shape"],
        params["class_weight"],
        params["nu"],
        params["Sclass"]
    )

    best_acc = 0
    best_params = None
    for decision_function_shape, class_weight, nu, Sclass in param_combinations:
        print(decision_function_shape, class_weight, nu, Sclass)
        fold_scores = []

        for train_idx, val_idx in kf.split(Xtrain):
            X_train = Xtrain[train_idx]
            X_val = Xtrain[val_idx]

            y_train = ytrain[train_idx]
            y_val = ytrain[val_idx]

            # Create model
            if Sclass == 'SVC' and nu == min(nulist):
                # Create model
                SVM = SVC(decision_function_shape = decision_function_shape, class_weight = class_weight)
                # Fit on training data
                SVM.fit(X_train, y_train)

                # Your accuracy function
                score = SVM.score(X_val, y_val)

                fold_scores.append(score)
            elif Sclass == 'SVC' and nu != min(nulist):
                score = 0

                fold_scores.append(score)
            else:
                SVM = NuSVC(decision_function_shape = decision_function_shape, class_weight = class_weight, nu = nu)
                SVM.fit(X_train, y_train)

                # Your accuracy function
                score = SVM.score(X_val, y_val)

                fold_scores.append(score)

        # Average performance across 5 folds
        mean_score = np.mean(fold_scores)
        if mean_score > best_acc:
            best_acc = mean_score
            best_params = decision_function_shape, class_weight, nu, Sclass
    return best_acc, best_params

#best_acc, best_params = Grid(X_train, y_train)
#best_acc, best_params = 0.88, ['ovo', 'balanced', 0.2, 'NuSVC']




def makeSVM(best_params, X_train, y_train):
    if best_params[3] == 'SVC':
        SVM = SVC(decision_function_shape = best_params[0], class_weight = best_params[1])
    else:
        SVM = NuSVC(decision_function_shape = best_params[0], class_weight = best_params[1], nu = best_params[2])
    
    SVM.fit(X_train, y_train)
    return SVM













## Neural Network



#input_layer_size = X_test.shape[1]

#class NeuralNetwork(nn.Module):
#    def __init__(self, input_layer_size, output_layer_size):
#        super().__init__()
#        self.layers = nn.Sequential(
#            nn.Linear(input_layer_size, 128),
#            nn.ReLU(),
#            nn.Linear(128, 128),
#            nn.ReLU(),
#            nn.Linear(128, output_layer_size),
#            nn.Softmax(dim = 1)
#        )
#
#    def forward(self, x):
#        return self.layers(x)
    
class NeuralNetwork(nn.Module):
    def __init__(
        self,
        input_layer_size,
        output_layer_size,
        hidden_layers,
        hidden_layer_size,
        activat
    ):
        super().__init__()

        layers = []
        if activat == 'ReLU':
            activation = nn.ReLU
        else:
            activation = nn.Sigmoid
        # First hidden layer
        layers.append(nn.Linear(input_layer_size, hidden_layer_size))
        layers.append(activation())

        # Additional hidden layers
        for _ in range(hidden_layers - 1):
            layers.append(nn.Linear(hidden_layer_size, hidden_layer_size))
            layers.append(activation())

        # Output layer
        layers.append(nn.Linear(hidden_layer_size, output_layer_size))
        layers.append(nn.Softmax(dim=1))

        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


## Best_params = [epochs, lr, momentum, optimizer, activation, num_layers, layer_size]
def makeNN(X_train, y_train, y_names, X_test, y_test, best_params):
    model = NeuralNetwork(X_train.shape[1], len(y_names), best_params[5], best_params[6], best_params[4])
    
    criterion = nn.CrossEntropyLoss()
    if best_params[3] == 'Adam':
        optimizer = optim.Adam(model.parameters(), lr = best_params[1])
    else:
        optimizer = optim.SGD(model.parameters(), lr = best_params[1], momentum = best_params[2], nesterov = True)
    
    X_train_tensor = torch.from_numpy(X_train).float()
    y_train_tensor = torch.from_numpy(y_train).long()
    
    epochs = best_params[0]

    for epoch in range(epochs):
        # Forward pass
        outputs = model(X_train_tensor)
        
        # Calculate loss
        loss = criterion(outputs, y_train_tensor)
    
        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
        #if (epoch + 1) % (epochs / 10) == 0:
            #print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")
    
    return model

def predictNN(model, X_test):
    X_test_tensor = torch.from_numpy(X_test).float()
    y_pred = model(X_test_tensor)
    y_pred = y_pred.detach().numpy()
    y_pred = np.argmax(y_pred, axis = 1)
    return y_pred

def NN_proba(model, X_test):
    X_test_tensor = torch.from_numpy(X_test).float()
    y_pred = model(X_test_tensor)
    y_pred = y_pred.detach().numpy()
    return y_pred



def Grid_NN(Xtrain, ytrain, y_names):
    params = {
        "epochs": [10000],
        "lr": [0.0001, 0.001, 0.01],
        "momentum": [0.01, 0.1],
        "optimizer": ['Adam', 'SGD'],
        "activation": ['ReLU', 'Sigmoid'],
        "num_layers": [1, 2, 3],
        "layer_size": [8, 32, 128]
    }


    # Generate all parameter combinations
    param_combinations = itertools.product(
        params["epochs"],
        params["lr"],
        params["momentum"],
        params["optimizer"],
        params["activation"],
        params["num_layers"],
        params["layer_size"]
    )

    best_acc = 0
    best_params = None
    for epochs, lr, momentum, optimizer, activation, num_layers, layer_size in param_combinations:
        print(epochs, lr, momentum, optimizer, activation, num_layers, layer_size)

        X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(Xtrain, ytrain, np.arange(len(Xtrain)), test_size = 0.20, random_state = None, stratify=ytrain)

        
        cur_params = [epochs, lr, momentum, optimizer, activation, num_layers, layer_size]
        # Create model
        model = makeNN(X_train, y_train, y_names, X_test, y_test, cur_params)
        
        # Predict clusters for validation data
        y_pred = predictNN(model, X_test)


        # Your accuracy function
        score = accuracy(y_pred, y_test)

        if score > best_acc:
            best_acc = score
            best_params = epochs, lr, momentum, optimizer, activation, num_layers, layer_size
    return best_acc, best_params





## XGBoost


def GridXGB(X_train, y_train):
    # Define the XGBoost model
    xgb = XGBClassifier(
        objective = "multi:softprob",
        eval_metric = "logloss",
        random_state = 42
    )
    
    # Hyperparameter grid
    param_grid = {
        'max_depth': [10, 30, 100, 300],
        'learning_rate': [0.1, 0.01, 0.001],
        'num_class': [17],
        #'eta': [0.3],
        #'gamma': [0],
        'num_boost_round': [10, 30, 100, 300],
    }
    
    # Set up GridSearchCV
    grid_search = GridSearchCV(
        estimator = xgb,
        param_grid = param_grid,
        scoring = "accuracy",
        cv = 5,
        n_jobs=-1,
        verbose=1
    )
    
    # Run the grid search
    grid_search.fit(X_train, y_train)
    
    best_max_depth = grid_search.best_params_["max_depth"]
    best_lr = grid_search.best_params_["learning_rate"]
    best_num_boost_round = grid_search.best_params_["num_boost_round"]
    return [best_max_depth, best_lr, best_num_boost_round]



def makeXGB(best_params, X_train, y_train):
    model = XGBClassifier(
        objective = "multi:softprob",
        eval_metric = "logloss",
        random_state = 42,
        learning_rate = best_params[1],
        max_depth = best_params[0],
        num_boost_round = best_params[2]
        )
    model.fit(X_train, y_train)
    return model


def XGB_proba(model, X_test):
    y_proba = model.predict_proba(X_test)
    return y_proba


















