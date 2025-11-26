import numpy as np
import matplotlib.pyplot as plt
import json
import os

def load_config(cfg_path="a2_config.json"): #Load a JSON config file
    if not os.path.isfile(cfg_path):
        print(f"[config] {cfg_path} not found. Using code defaults.")
        return {}
    with open(cfg_path, "r") as f: #Open the config file for reading
        cfg = json.load(f) #Parse JSON into a Python dict
    print(f"[config] Loaded {cfg_path}") #Log successful load
    return cfg #Return parsed configuration

CFG = load_config("a2_config.json") #Load configuration into global CFG

def cfg_get(path, default=None): #Helper to get nested config values
    cur = CFG #Start at top level CFG dict
    for key in path.split("."): #Traverse each level of the dotted path
        if not isinstance(cur, dict) or key not in cur: #Missing path or not a dict
            return default #Return provided default
        cur = cur[key] #Descend one level
    return cur #Return found value

np.random.seed(cfg_get("seeds.global", 42)) #Set global random seed for reproducibility
fold_seed = cfg_get("seeds.fold_seed", 42)

#Part A: Freed Forward Network (Forward Pass Only )
base_dir = cfg_get("paths.base_dir", os.path.dirname(os.path.abspath(__file__))) #Automatically use the folder where this script is saved
datasets_D = {
    "16-bin": cfg_get("paths.datasets.16_bin", os.path.join(base_dir, "L30fft16.out")),
    "32-bin": cfg_get("paths.datasets.32_bin", os.path.join(base_dir, "L30fft_32.out")),
    "64-bin": cfg_get("paths.datasets.64_bin", os.path.join(base_dir, "L30fft_64.out")),
    "150-bin": cfg_get("paths.datasets.150_bin", os.path.join(base_dir, "L30fft150.out")),

}
results_dir = cfg_get("paths.results_dir", os.path.join(base_dir, "PartD_results"))
os.makedirs(results_dir, exist_ok=True)

partA_key  = cfg_get("partA.file", "64_bin")
file_path  = cfg_get(f"paths.datasets.{partA_key}", datasets_D["64-bin"])

with open(file_path, "r", errors="ignore") as f: #Open the file in text mode and ignore decoding errors
    text = f.read() #Read entire file contents as a string
    #Keep only numeric/float-friendly characters and replace others with spaces
    clean_text = ''.join(ch if ch.isdigit() or ch in '.-+Ee \n\t' else ' ' for ch in text)
    data = [float(x) for x in clean_text.split()] #Split on whitespace and convert tokens to float


num_samples = int(data[0]) #Number of samples
num_bins = int(data[1]) #Number of features per sample
samples = [] #Will store tuples of labels and features

#Extract each sample:
index = 2 #Start reading after header values (num_samples, num_bins)
for _ in range(num_samples): #Iterate over all samples declared in header
    label = int(data[index]) #First value per sample is the class label
    features = np.array(data[index + 1:index + 1 + num_bins]) #Next num_bins values are the feature vector
    samples.append((label, features)) #Append
    index += 1 + num_bins #Advance the index to the next sample block

#Prepare inputs(X) and outputs (Y)
X = np.array([s[1] for s in samples]) #Stack feature vectors to shape
Y = np.array([[1, 0] if s[0] == 0 else [0, 1] #good = [1,0], bad =[0,1]
              for s in samples]) #shape: (53, 2)

X = X / (np.max(X, axis=0, keepdims=True) + 1e-12) #Per feature normalization to [0,1] to avoid division by zero

#Define a simple 3 layer network
input_size = num_bins #Input dimensionality equals number of bins
hidden_size =  10 #Number of hidden units
output_size = 2 #good or bad

#Intialize weights, which will be smalle random numbers
W1 = np.random.randn(input_size, hidden_size) * np.sqrt(1.0 / input_size) #Weights input to hidden
b1 = np.zeros((1, hidden_size))
W2 = np.random.randn(hidden_size, output_size) * np.sqrt(1.0 / hidden_size) #Weights hidden to output
b2 = np.zeros((1, output_size)) #Bias for output layer

#Activation Function, i will be using Sigmoid
def sigmoid(x):
    # clip avoids overflow in exp
    x = np.clip(x, -50, 50)
    return 1.0 / (1.0 + np.exp(-x))

#Forward Pass
def forward(X):
    z1 = np.dot(X, W1) + b1 #Linear transform for hidden layer
    a1 = sigmoid(z1) #Nonlinear activation (hidden)
    z2 = np.dot(a1, W2) + b2  #Linear transform for output layer
    a2 = sigmoid(z2) #Sigmoid output
    return a1, a2 #Return both hidden and final activations

#Run forawrd pass once 
hidden_out, final_out = forward(X) #Compute predictions for all samples
print("Sample output( first 3 rows): ")
print(final_out[:3]) #Show first 3 prediction rows

# Step 2: Add Backpropgation
def sigmoid_derivative(x): #Derivative of sigmoid when given actvation x
    return x*(1-x)

learning_rate = 0.1 #Step size for gradient descent
epochs = 150 #Number of training iterations over the whole dataset

for epoch in range(epochs):
    #Forward
    a1, a2 = forward(X) #Compute network outputs on current weight

    error = a2 - Y #Prediction error
    d_output = error * sigmoid_derivative(a2) #Gradient at output layer
    error_hidden = np.dot(d_output, W2.T) #Backpropagate error to hidden layer
    d_hidden = error_hidden * sigmoid_derivative(a1) #Gradient at hidden layer

    #Update Weights
    W2 -= np.dot(a1.T, d_output) * learning_rate #Update hidden to output weights
    b2 -= np.sum(d_output, axis=0, keepdims=True) * learning_rate #Update output bias
    W1 -= np.dot(X.T, d_hidden) * learning_rate #Update input to hidden weights
    b1 -= np.sum(d_hidden, axis=0, keepdims=True) * learning_rate #Update hidden bias


#Step 3: Train to memorize the data

#Evaluate training accuracy
_, final_output = forward(X) #Final predictions after training
predictions = np.argmax(final_output, axis=1) #Predicted class indices
actual = np.argmax(Y, axis=1) #True class indices from one-hot labels
accuracy = np.mean(predictions == actual) * 100 #Percentage accuracy on training data

print("Training Accuracy: {:.2f}%" .format(accuracy)) #Report training accuracy
print("Predicted (first 10): ", predictions[:10]) #Show first 10 predicted labels
print("Actual (first 10): ", actual[:10]) #Show first 10 true labels
np.savez("weights_memorize_64bin.npz", W1=W1, b1=b1, W2=W2, b2=b2) #Save weights for resue later

#Part B:
#Keeps class balance
def make_stratified_kfold3(labels, seed=42): #Create 3 stratified folds
    labels = np.asarray(labels) #Ensure NumPy array
    class0Index = np.where(labels == 0)[0] #Indices for class 0
    class1Index = np.where(labels == 1)[0] #Indices for class 1

    rng = np.random.default_rng(seed) #Generator with fixed seed
    rng.shuffle(class0Index) #Shuffle indices within class 0
    rng.shuffle(class1Index) #Shuffle indices within class 1

    #split each class into 3 equal chunks
    parts0 = np.array_split(class0Index, 3)
    parts1 = np.array_split(class1Index, 3)

    folds = [] #Collect fold index arrays
    for k in range(3): #For each fold k
        fold = np.concatenate([parts0[k], parts1[k]]) #Combine kth chunk of each class
        rng.shuffle(fold) #Shuffle within the fold
        folds.append(fold) #Shuffle within the fold
    return folds #list of 3 arrays with indices

#Initialize parameters, this is a helper (fresh weights per split)
def initalize_parameters(input_size, hidden_size, output_size, seed=None):
    if seed is not None:
        np.random.seed(seed) #Seed for reproducibility
    W1 = np.random.randn(input_size, hidden_size) * np.sqrt(1.0 / input_size) #Input to hidden weights
    b1 = np.zeros((1, hidden_size)) #Hidden bias
    W2 = np.random.randn(hidden_size, output_size) * np.sqrt(1.0 / hidden_size) #Hidden to output weight
    b2 = np.zeros((1, output_size)) #Output bias
    return W1,b1,W2,b2 #Return tuple of parameters

#Forward pass with explicit parameters
def forward_with_parameters(Xb, W1, b1, W2, b2): #Compute activations for given specific weights
    z1 = np.dot(Xb, W1) + b1 #Hidden pre-activation
    a1 = sigmoid(z1) #Hidden activation
    z2 = np.dot(a1, W2) + b2 # Output pre-activation
    a2 = sigmoid(z2) #Output activation
    return a1, a2 #Return hidden and output activations

#Train the network on one train/test split and track metrics
def train_one_split(X_train, Y_train, X_test, Y_test, hidden_size=10, lr=0.1, epochs=100, seed=123):
    input_size = X_train.shape[1] #Feature dimension
    output_size = Y_train.shape[1] #Number of classes
    W1, b1, W2, b2 = initalize_parameters(input_size, hidden_size, output_size, seed=seed)

    train_mse_hist = [] #Track training MSE per epoch
    test_mse_hist = [] #Track test MSE per epoch

    for ep in range(epochs): #epoch loop

        #forward (train) 
        a1, a2 = forward_with_parameters(X_train, W1, b1, W2, b2) #Train predictions

        #global averge error over the whole training set for this epoch
        train_mse = np.mean((Y_train - a2) ** 2) #Compute training MSE
        train_mse_hist.append(train_mse) #Log training MSE

        #evaluate on test split
        _, a2_test = forward_with_parameters(X_test, W1, b1, W2, b2) #Test predictions
        test_mse = np.mean((Y_test - a2_test) ** 2) #Compute test MSE
        test_mse_hist.append(test_mse) #Log test MSE

        #backprop
        error = a2 - Y_train #Output error
        d_output = error * sigmoid_derivative(a2) #Output layer gradient
        error_hidden = np.dot(d_output, W2.T) #Hidden layer error via backprop
        d_hidden = error_hidden * sigmoid_derivative(a1) #Hidden layer gradient

        #Gradient descent parameter updates
        W2 -= np.dot(a1.T, d_output) * lr #Update W2
        b2 -= np.sum(d_output, axis=0, keepdims=True) * lr #Update b2
        W1 -= np.dot(X_train.T, d_hidden) * lr #Update W1
        b1 -= np.sum(d_hidden, axis=0, keepdims=True) * lr #Update b1

        #final accuracies (for reporting)
        _, a2_train = forward_with_parameters(X_train, W1, b1, W2, b2) #Train predictions for accuracy
        _, a2_test = forward_with_parameters(X_test, W1, b1, W2, b2) #Test predictions for accuracy
        train_pred = np.argmax(a2_train, axis=1) #Train predicted labels
        test_pred = np.argmax(a2_test, axis=1) #Test predicted labels
        train_acc = np.mean(train_pred == np.argmax(Y_train, axis=1)) * 100.0 #Train accuracy
        test_acc = np.mean(test_pred == np.argmax(Y_test, axis=1)) * 100.0 #Test accuracy

    return {
        "train_mse": train_mse_hist, #Training MSE history
        "test_mse" : test_mse_hist, #Test MSE history
        "train_acc": train_acc, #Final train accuracy after last epoch
        "test_acc": test_acc, #Final test accuracy after last epoch
        "params": (W1, b1, W2, b2), #Trained parameters
    }

labels = np.argmax(Y, axis=1) #0 for good, 1 for bad
folds = make_stratified_kfold3(labels, seed=fold_seed) #Build 3 folds with fixed seed

#This is a helper to extract train/test arrays for a given fold index
def get_split(fold_index): #Return arrays for a specific held-out fold
    test_index = folds[fold_index] #Indices used for testing
    train_idx = np.concatenate([folds[i] for i in range(3) if i != fold_index]) #Remaining indices for training
    return X[train_idx], Y[train_idx], X[test_index], Y[test_index] #Return the split

#config for Part B
hidden_sizes = cfg_get("partB.hidden_sizes", [8, 16, 32]) #vary hidden layers
epochs = cfg_get("partB.epochs", 100) #Number of epochs per training run
lr = cfg_get("partB.learning_rate", 0.1) #Learning rate

print("Part B")
results_by_hidden = {} #Store results for each hidden size

for h in hidden_sizes:  #Loop over hidden sizes
    print("Hidden Size") 
    fold_histories = [] #Collect results per fold
    for k in range(3): #3 fold
        Xtr, Ytr, Xte, Yte = get_split(k) #Get train/test for fold k
        res = train_one_split(Xtr, Ytr, Xte, Yte, hidden_size=h, lr=lr, epochs=epochs, seed=100 + k) #Train/eval
        fold_histories.append(res) #Save fold result
        print(f"Fold {k+1}/3: Train Acc: {res['train_acc']:.2f}% | Test Acc: {res['test_acc']:.2f}%") #Report

        #plot graph
        plt.figure()
        plt.plot(res["train_mse"], label="Train MSE") #Training MSE curve
        plt.plot(res["test_mse"], label="Test MSE") #Test MSE curve
        plt.xlabel("Epoch") #X-axis label
        plt.ylabel("Global Average Error (MSE)") #Y-axis label
        plt.title(f"Part B — Hidden={h} | Fold {k+1}/3") #Plot title
        plt.legend()
        plt.tight_layout()

    #summarize across folds for this hidden size
    avg_train_acc = np.mean([r["train_acc"] for r in fold_histories]) #Mean training accuracy across folds
    avg_test_acc  = np.mean([r["test_acc"]  for r in fold_histories]) ## Mean test accuracy across folds
    print(f"Hidden={h}: Avg Train Acc={avg_train_acc:.2f}% | Avg Test Acc={avg_test_acc:.2f}%") #Log summary

    results_by_hidden[h] = fold_histories #Store per-hidden-size results

#Part C
def train_oneSplit_momentum(X_train, Y_train, X_test, Y_test, hidden_size=10, lr=0.03, epochs=200, seed=123, betaMax=0.9,
                            betaOffThreshold=0.05):
    
    input_size = X_train.shape[1] #Feature count
    output_size = Y_train.shape[1] #Class count
    W1, b1, W2, b2 = initalize_parameters(input_size, hidden_size, output_size, seed=seed) #Init W/b

    #velocities (same shapes as params)
    vW1 = np.zeros_like(W1); vb1 = np.zeros_like(b1) #Momentum buffer for (W1, b1)
    vW2 = np.zeros_like(W2); vb2 = np.zeros_like(b2) #Momentum buffer for (W2, b2)

    train_mse_hist = [] #History of training MSE
    test_mse_hist = [] #History of test MSE
    beta_hist = []  #History of dynamic beta

    for ep in range(epochs):

        #forward(train)
        a1, a2 = forward_with_parameters(X_train, W1, b1, W2, b2) #Forward on train

        #global average error
        train_mse = np.mean((Y_train - a2) ** 2) #Compute train MSE
        train_mse_hist.append(train_mse) #Log

        #evaluate on test split
        _, a2_test = forward_with_parameters(X_test, W1, b1, W2, b2) #Forward on test
        test_mse = np.mean((Y_test - a2_test) ** 2) #Compute test MSE
        test_mse_hist.append(test_mse) #Log

        beta = betaMax * min(1.0, train_mse / (betaOffThreshold + 1e-12)) #Dynamic momentum factor beta
        beta_hist.append(beta) #Record beta

        #backprop
        error = a2 - Y_train #Output error
        d_output = error * sigmoid_derivative(a2) #Output gradient
        error_hidden = np.dot(d_output, W2.T) #Hidden error
        d_hidden = error_hidden * sigmoid_derivative(a1) #Hidden gradient

        gW2 = np.dot(a1.T, d_output) #Gradient W2
        gb2 = np.sum(d_output, axis=0, keepdims=True) #Gradient b2
        gW1 = np.dot(X_train.T, d_hidden) #Gradient W1
        gb1 = np.sum(d_hidden, axis=0, keepdims=True) #Gradient b1

        #momentum updates
        vW2 = beta * vW2 + gW2 
        vb2 = beta * vb2 + gb2
        vW1 = beta * vW1 + gW1
        vb1 = beta * vb1 + gb1

        #Apply velocity
        W2 -= lr * vW2
        b2 -= lr * vb2
        W1 -= lr * vW1
        b1 -= lr * vb1

    #final accuracies
    _, a2_train = forward_with_parameters(X_train, W1, b1, W2, b2) #Final train forward
    _, a2_test = forward_with_parameters(X_test,  W1, b1, W2, b2) #Final test forward
    train_pred = np.argmax(a2_train, axis=1) #Train predictions
    test_pred = np.argmax(a2_test, axis=1) #Test predictions
    train_acc = np.mean(train_pred == np.argmax(Y_train, axis=1)) * 100.0 #Train acc %
    test_acc = np.mean(test_pred == np.argmax(Y_test, axis=1)) * 100.0 #Test acc %

    return {
        "train_mse": train_mse_hist, #Train MSE history
        "test_mse": test_mse_hist, #Test MSE history
        "beta": beta_hist, #Momentum beta history
        "train_acc": train_acc, #Final train accuracy
        "test_acc": test_acc,  #Final test accuracy
        "params": (W1,b1,W2,b2), #Trained params
    }

hidden_sizesToTryC = cfg_get("partC.hidden_sizes", [8, 16, 32]) #hidden sizes
epochs_C = cfg_get("partC.epochs", 200) #Epochs
lr_C = cfg_get("partC.learning_rate", 0.03) #Learning rate
beta_max = cfg_get("partC.beta_max", 0.9) #Max momentum
betaOffThreshold = cfg_get("partC.beta_off_threshold", 0.15) #Threshold for turning off momentum

print("Part C")
results_with_momentum = {} #Store results keyed by hidden size

for h in hidden_sizesToTryC: #Loop over hidden sizes
    print("(Momentum) Hidden Size")
    fold_histories_C = [] #Collect fold results for this size
    for k in range(3): #Three folds as before
        #Get train/test split from the same folds built in Part B
        test_index = folds[k] #Test indices
        train_index = np.concatenate([folds[i] for i in range(3) if i != k]) #Train indices
        Xtr, Ytr = X[train_index], Y[train_index] #Train arrays
        Xte, Yte = X[test_index],  Y[test_index] #Test arrays

        resC = train_oneSplit_momentum( #Train with momentum
            Xtr, Ytr, Xte, Yte,
            hidden_size=h, lr=lr_C, epochs=epochs_C, seed=200 + k,
            betaMax=beta_max, betaOffThreshold=betaOffThreshold
        )
        fold_histories_C.append(resC) #Save result

        print(f"Fold {k+1}/3: Train Acc: {resC['train_acc']:.2f}% | Test Acc: {resC['test_acc']:.2f}%") #Report

        #plot figure
        plt.figure()
        plt.plot(range(epochs_C), resC["train_mse"], label="Train MSE", linewidth=1.5) #Train curve
        plt.plot(range(epochs_C), resC["test_mse"],  label="Test MSE",  linewidth=1.5) #Test curve
        plt.xlabel("Epoch")
        plt.ylabel("Global Average Error (MSE)")
        plt.title(f"Part C — Momentum (Betamax={beta_max}, thr={betaOffThreshold}) | Hidden={h} | Fold {k+1}/3")
        plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()

    avg_train_acc = np.mean([r["train_acc"] for r in fold_histories_C]) #Mean train acc over folds
    avg_test_acc  = np.mean([r["test_acc"]  for r in fold_histories_C]) #Mean test acc over folds
    print(f"(Momentum) Hidden={h}: Avg Train Acc={avg_train_acc:.2f}% | Avg Test Acc={avg_test_acc:.2f}%")

    results_with_momentum[h] = fold_histories_C #Save per-size results

#Part D
import os, csv
base_dir = os.path.dirname(os.path.abspath(__file__)) #Automatically use the folder where this script is saved
datasets_D = {
    "16-bin": base_dir + r"\L30fft16.out",
    "32-bin": base_dir + r"\L30fft_32.out",
    "150-bin": base_dir + r"\L30fft150.out",
}
hidden_size_D = cfg_get("partD.hidden_size", 16) #Keep one hidden size for fair dataset comparison
epochs_D = cfg_get("partD.epochs", 300) #Epoch count
lr_D = cfg_get("partD.learning_rate", 0.05) #Learning rate
beta_max = cfg_get("partD.beta_max", 0.9)  #Max momentum
betaOffThreshold = cfg_get("partD.beta_off_threshold", 0.15) # Momentum off threshold
numRuns = cfg_get("partD.num_runs", 25)  #Number of repeated runs per dataset


use_datasets_keys = cfg_get("partD.use_datasets", ["16_bin", "32_bin", "150_bin"]) #Which datasets to include

datasets_D = {} #Rebuild datasets_D based on config keys
for key in use_datasets_keys: #Iterate requested dataset keys
    path = cfg_get(f"paths.datasets.{key}") #Resolve path from config
    if path:
        display_name = key.replace("_", "-") #"16_bin" -> "16-bin"
        datasets_D[display_name] = path #Save into dict
os.makedirs(results_dir, exist_ok=True) #Ensure results dir exists

def loadOut_file(path): #Read .out file and return normalized X, one hot Y
    with open(path, "r", errors="ignore") as f: #Open file
        txt = f.read() #Read all text
    clean = ''.join(ch if (ch.isdigit() or ch in '.-+Ee \n\t') else ' ' for ch in txt) #Filter chars
    vals = [float(x) for x in clean.split()] #Tokenize to floats
    ns = int(vals[0]); nb = int(vals[1]) #Header, num samples, num bins
    idx = 2 #Cursor after header
    samples_local = [] #Temp sample storage
    for _  in range(ns): #Iterate all samples
        label = int(vals[idx]); feats = np.array(vals[idx+1:idx+1+nb], dtype=np.float64) #Label, features
        samples_local.append((label, feats)) #Store sample
        idx += 1 + nb #Advance cursor
    Xd = np.array([s[1] for s in samples_local], dtype=np.float64) #Stack features
    Yd = np.array([[1,0] if s[0]==0 else [0,1] for s in samples_local], dtype=np.float64) #One hot labels
    Xd = Xd / (np.max(Xd, axis=0, keepdims=True) + 1e-12) #Normalize features column wise
    return Xd, Yd #Return arrays

def evaluateDataset_withRepeats(name, path, repeats, hidden_size, lr, epochs, beta_max, betaOffThreshold, results_dir):
    #Run K=3 folds per repeat with differnt seeds, average metrics
    all_train_acc, all_test_acc = [], [] #Accumulators for accuracy
    all_train_mse, all_test_mse = [], [] #Accumulators for MSE
    
    #Collect rows to save for this dataset
    rows = [] #CSV rows for per-run details
    runs_csv_path = os.path.join(results_dir, f"{name}_runs.csv") #Path to write per run CSV

    for r in range(repeats): #Repeat loop
        Xd, Yd = loadOut_file(path) #Load dataset each repeat
        labels_d = np.argmax(Yd, axis=1)
        folds_d = make_stratified_kfold3(labels_d, seed=1000 + r) #New stratified folds per repeat

        for k in range(3): #3 fold CV inside each repeat
            test_index = folds_d[k] #Test indices
            train_index = np.concatenate([folds_d[i] for i in range(3) if i != k]) #Train indices
            Xtr, Ytr = Xd[train_index], Yd[train_index] #Train data
            Xte, Yte = Xd[test_index],  Yd[test_index] #Test data

            res = train_oneSplit_momentum( #Train momentum model
                Xtr, Ytr, Xte, Yte,
                hidden_size=hidden_size, lr=lr, epochs=epochs, seed=2000 + r*10 + k, betaMax=beta_max, betaOffThreshold=betaOffThreshold
            )

            #Final epoch MSEs (global avergae error) + accuracies
            all_train_acc.append(res["train_acc"]) #Accumulate train acc
            all_test_acc.append(res["test_acc"]) #Accumulate test acc
            all_train_mse.append(res["train_mse"][-1]) #Accumulate final train MSE
            all_test_mse.append(res["test_mse"][-1]) #Accumulate final test MSE

            #
            rows.append([ #Append one line to CSV table
                r + 1, #Repeat index
                k + 1, #Fold index
                f"{res['train_acc']:.4f}", #Train acc %
                f"{res['test_acc']:.4f}", #Test acc %
                f"{res['train_mse'][-1]:.6f}", #Final train MSE
                f"{res['test_mse'][-1]:.6f}", #Final test MSE
            ])
        
        
        os.makedirs(results_dir, exist_ok=True) #Ensure dir exists
        with open(runs_csv_path, "w", newline="") as fh: #Write per run CSV (overwrites each repeat)
            w = csv.writer(fh) #CSV writer
            w.writerow(["run", "fold", "train_acc_percent","test_acc_percent","final_train_mse","final_test_mse"]) #Header
            w.writerows(rows) #Body

    return {
        "avg_train_acc": np.mean(all_train_acc) if all_train_acc else float("nan"), #Mean train acc
        "avg_test_acc":  np.mean(all_test_acc)  if all_test_acc  else float("nan"), #Mean test acc
        "avg_train_mse": np.mean(all_train_mse) if all_train_mse else float("nan"), #Mean train MSE
        "avg_test_mse":  np.mean(all_test_mse)  if all_test_mse else float("nan"), #Mean test MSE
        "runs_csv": runs_csv_path, #Path to CSV with per-repeat/fold lines
        "n_runs": repeats, #Number of repeats
        "n_folds_per_run": 3 #Folds per repeat
    }

print("Part D")
summary_rows = []
os.makedirs(results_dir, exist_ok=True) #Ensure output directory
for name, path in datasets_D.items(): #Iterate selected datasets
    print(f"\nRunning dataset: {name}") #Log dataset name
    res = evaluateDataset_withRepeats( #Evaluate with repeated 3-folds
        name, path, repeats=numRuns, hidden_size=hidden_size_D,
        lr=lr_D, epochs=epochs_D, beta_max=beta_max,
        betaOffThreshold=betaOffThreshold,results_dir=results_dir
    )
    summary_rows.append((name, res)) #Save result
    print(f"Saved per-run details to: {res.get('runs_csv','(not saved)')}") #Log CSV path
    print(f"Avg Train Acc: {res['avg_train_acc']:.2f}% | Avg Test Acc: {res['avg_test_acc']:.2f}%") #Print averages
    print(f"Avg Train MSE: {res['avg_train_mse']:.5f} | Avg Test MSE: {res['avg_test_mse']:.5f}") #Print MSEs

#Print Table
print("\nPart D Results (Momentum)")
print(f"{'Dataset':<12} | {'Avg Train Acc %':>15} | {'Avg Test Acc %':>14} | {'Avg Train MSE':>12} | {'Avg Test MSE':>11}") #Table header
print("-"*73)
for name, res, in summary_rows: #Iterate results
    print(f"{name:<12} | {res['avg_train_acc']:15.2f} | {res['avg_test_acc']:14.2f} | {res['avg_train_mse']:12.5f} | {res['avg_test_mse']:11.5f}") #One row
print("-"*73)
print(f"Each value is averaged over {numRuns} runs × 3 folds per run = {numRuns*3} trials per dataset") #Footnote


summary_csv_path = os.path.join(results_dir, "PartD_summary.csv") #Path to summary CSV
with open(summary_csv_path, "w", newline="") as fh: #Open file to write summary
    w = csv.writer(fh) #CSV writer
    w.writerow(["dataset", "avg_train_acc_percent", "avg_test_acc_percent", "avg_train_mse", "avg_test_mse", "runs", "folds_per_run"])
    for name, res in summary_rows: #For each dataset
        w.writerow([name, f"{res['avg_train_acc']:.4f}", f"{res['avg_test_acc']:.4f}", f"{res['avg_train_mse']:.6f}", f"{res['avg_test_mse']:.6f}", numRuns, 3])

print(f"Summary saved to: {summary_csv_path}")

#Part E: 5-Layer Network
print("Part E")
def train_oneSplit_5layer_momentum(X_train, Y_train, X_test, Y_test, h1=32, h2=16, h3=8, lr=0.05, epochs=600, betaMax=0.9, betaOffThreshold=0.1, seed=123):
    np.random.seed(seed) #Seed RNG for reproducibility
    in_size = X_train.shape[1] #Input dimension
    out_size = Y_train.shape[1] #Output classes

   
    W1 = np.random.randn(in_size, h1) * np.sqrt(1.0 / in_size) #Input to h1 weights
    b1 = np.zeros((1, h1)) #Bias h1
    W2 = np.random.randn(h1, h2) * np.sqrt(1.0 / h1) #h1 to h2 weights
    b2 = np.zeros((1, h2)) #Bias h2
    W3 = np.random.randn(h2, h3) * np.sqrt(1.0 / h2) #h2 to h3 weights
    b3 = np.zeros((1, h3)) #Bias h3
    W4 = np.random.randn(h3, out_size) * np.sqrt(1.0 / h3) #h3 to out weights
    b4 = np.zeros((1, out_size)) #Bias out

    vW1 = np.zeros_like(W1); vb1 = np.zeros_like(b1) #Momentum for W1,b1
    vW2 = np.zeros_like(W2); vb2 = np.zeros_like(b2) #Momentum for W2,b2
    vW3 = np.zeros_like(W3); vb3 = np.zeros_like(b3) #Momentum for W3,b3
    vW4 = np.zeros_like(W4); vb4 = np.zeros_like(b4) #Momentum for W4,b4

    train_mse_hist, test_mse_hist = [], [] #Histories for MSE

    for ep in range(epochs):
        #forward
        z1 = np.dot(X_train, W1) + b1 #Layer 1 pre-activation
        a1 = sigmoid(z1) #Layer 1 activation
        z2 = np.dot(a1, W2) + b2 #Layer 2 pre-activation
        a2 = sigmoid(z2) #Layer 2 activation
        z3 = np.dot(a2, W3) + b3 #Layer 3 pre-activation
        a3 = sigmoid(z3) #Layer 3 activation
        z4 = np.dot(a3, W4) + b4 #Output pre-activation
        a4 = sigmoid(z4) #Output activation

        train_mse = np.mean((Y_train - a4)**2) #Train MSE
        train_mse_hist.append(train_mse)

        z1t = np.dot(X_test, W1) + b1 #Test layer 1 pre-activation
        a1t = sigmoid(z1t) #Test layer 1 activation
        z2t = np.dot(a1t, W2) + b2 #Test layer 2 pre-activation
        a2t = sigmoid(z2t) #Test layer 2 activation
        z3t = np.dot(a2t, W3) + b3 #Test layer 3 pre-activation
        a3t = sigmoid(z3t) #Test layer 3 activation
        z4t = np.dot(a3t, W4) + b4 #Test output pre-activation
        a4t = sigmoid(z4t) #Test output activation
        test_mse_hist.append(np.mean((Y_test - a4t) ** 2)) #Append test MSE

        beta = betaMax * min(1.0, train_mse / (betaOffThreshold + 1e-12)) #Dynamic beta

        d4 = (a4 - Y_train)*sigmoid_derivative(a4) #Output delta
        d3 = np.dot(d4, W4.T)*sigmoid_derivative(a3) #Layer 3 delta
        d2 = np.dot(d3, W3.T)*sigmoid_derivative(a2) #Layer 2 delta
        d1 = np.dot(d2, W2.T)*sigmoid_derivative(a1) #Layer 1 delta

        gW4 = np.dot(a3.T, d4); gb4 = np.sum(d4, axis=0, keepdims=True) #Gradient W4,b4
        gW3 = np.dot(a2.T, d3); gb3 = np.sum(d3, axis=0, keepdims=True) #Gradient W3,b3
        gW2 = np.dot(a1.T, d2); gb2 = np.sum(d2, axis=0, keepdims=True) #Gradient W2,b2
        gW1 = np.dot(X_train.T, d1); gb1 = np.sum(d1, axis=0, keepdims=True) #Fradient W1,b1

        
        vW4 = beta * vW4 + gW4; vb4 = beta * vb4 + gb4 #Update W4,b4
        vW3 = beta * vW3 + gW3; vb3 = beta * vb3 + gb3 #Update W3,b3
        vW2 = beta * vW2 + gW2; vb2 = beta * vb2 + gb2 #Update W2,b2
        vW1 = beta * vW1 + gW1; vb1 = beta * vb1 + gb1 #Update W1,b1

        #Apply updates
        W4 -= lr * vW4; b4 -= lr * vb4
        W3 -= lr * vW3; b3 -= lr * vb3
        W2 -= lr * vW2; b2 -= lr * vb2
        W1 -= lr * vW1; b1 -= lr * vb1

    #Final accuracies
    _, a1 = None, sigmoid(np.dot(X_train, W1) + b1) #Recompute forward train
    a2 = sigmoid(np.dot(a1, W2) + b2) #Train layer 2 activation
    a3 = sigmoid(np.dot(a2, W3) + b3) #Train layer 3 activation
    a4 = sigmoid(np.dot(a3, W4) + b4) #Train output activation
    train_pred = np.argmax(a4, axis=1) #Train predictions

    #Test layer activations
    a1t = sigmoid(np.dot(X_test, W1) + b1)
    a2t = sigmoid(np.dot(a1t, W2) + b2)
    a3t = sigmoid(np.dot(a2t, W3) + b3)
    a4t = sigmoid(np.dot(a3t, W4) + b4)
    test_pred = np.argmax(a4t, axis=1) #Test predictions

    train_acc = np.mean(train_pred == np.argmax(Y_train, axis=1))*100 #Train accuracy %
    test_acc  = np.mean(test_pred  == np.argmax(Y_test, axis=1))*100 #Test accuracy %

    return{
        "train_mse": train_mse_hist, #Train MSE history
        "test_mse": test_mse_hist, #Test MSE history
        "train_acc": train_acc, #Final train accuracy
        "test_acc": test_acc #Final test accuracy
    }

#Run 5 layer model using best dataset
partE_dataset_key = cfg_get("partE.dataset", "16_bin") #16-bin the best dataset
best_dataset_path = cfg_get(f"paths.datasets.{partE_dataset_key}", datasets_D.get("16-bin")) #Resolve path
epochs_E = cfg_get("partE.epochs", 600) #Epochs
lr_E = cfg_get("partE.learning_rate", 0.05) #Learning rate
beta_max_E = cfg_get("partE.beta_max", 0.9) #Max beta
betaOffThreshold_E = cfg_get("partE.beta_off_threshold", 0.15) #Beta off threshold

Xd, Yd = loadOut_file(best_dataset_path) #Load dataset
labels_E = np.argmax(Yd, axis=1) #Labels from one hot
folds_E = make_stratified_kfold3(labels_E, seed=fold_seed) #Build 3 folds

results_5layer = [] #Hold per fold results
for k in range(3): #Loop over folds
    test_index = folds_E[k] #Test indices for fold k
    train_index = np.concatenate([folds_E[i] for i in range(3) if i != k]) #Train indices
    Xtr, Ytr = Xd[train_index], Yd[train_index] #Train arrays
    Xte, Yte = Xd[test_index], Yd[test_index] #Test arrays
    res = train_oneSplit_5layer_momentum( #Train 5-layer model
        Xtr, Ytr, Xte, Yte,
        h1=32, h2=16, h3=8,
        lr=lr_E, epochs=epochs_E,
        betaMax=beta_max, betaOffThreshold=betaOffThreshold, seed=500+k #Use Part C/D params
    )
    results_5layer.append(res) #Save fold result
    print(f"Fold {k+1}/3: Train Acc {res['train_acc']:.2f}% | Test Acc {res['test_acc']:.2f}%") #Log

avg_train_acc = np.mean([r["train_acc"] for r in results_5layer]) #Avg train acc across folds
avg_test_acc  = np.mean([r["test_acc"] for r in results_5layer]) #Avg test acc across folds

print(f"Avg | {avg_train_acc} | {avg_test_acc}") #Print Avg

plt.figure()
for i, r in enumerate(results_5layer): #Plot all folds
    plt.plot(r["train_mse"], label=f"Train Fold {i+1}") #Train MSE curve
    plt.plot(r["test_mse"], linestyle="--", label=f"Test Fold {i+1}") #Test MSE curve
plt.xlabel("Epochs") #X label
plt.ylabel("MSE (Global Error)") #Y label
plt.title("Part E: 5-Layer Network (3 Hidden Layers)")
plt.legend()
plt.tight_layout()


#Part F
def softmax(z):
    exp_z = np.exp(z - np.max(z, axis=1, keepdims=True)) #Shift then take expoential
    return exp_z / np.sum(exp_z, axis=1, keepdims=True) #Normailize along classes

def train_oneSplit_softmax(X_train, Y_train, X_test, Y_test, lr=0.01, epochs=600, seed=42, beta_max=0.9, betaOffThreshold=0.3):
    np.random.seed(seed) #Send RNG
    input_size = X_train.shape[1] #Input dimension
    output_size = Y_train.shape[1] #Number of classes

    #5 layers: input 32-16-8 - output
    sizes = [input_size, 32, 16, 8, output_size] #Layer sizes
    W, b = [], [] #Params lists
    for i in range(len(sizes) - 1): #For each layer pair
        W.append(np.random.randn(sizes[i], sizes[i + 1]) * np.sqrt(1.0 / sizes[i])) #Init weights
        b.append(np.full((1, sizes[i + 1]), 0.1)) #Init biases to 0.1

    
    vW = [np.zeros_like(Wi) for Wi in W]
    vb = [np.zeros_like(bi) for bi in b]

    eps = 1e-12 #Small epsilon for stability
    for ep in range(epochs):
        #Forward pass
        a1 = sigmoid(np.dot(X_train, W[0]) + b[0])
        a2 = sigmoid(np.dot(a1, W[1]) + b[1])
        a3 = sigmoid(np.dot(a2, W[2]) + b[2])
        z4 = np.dot(a3, W[3]) + b[3]
        a4 = softmax(z4)

        #compute dynamic momentum
        train_ce = -np.mean(np.sum(Y_train * np.log(a4 + eps), axis=1)) #Cross entropy loss
        beta = beta_max * min(1.0, train_ce / (betaOffThreshold + eps)) #Beta bsed on CE

        #Backprop (Softmax + cross entropy simplifies gradient)
        d4 = a4 - Y_train
        d3 = np.dot(d4, W[3].T) * (a3 * (1 - a3))
        d2 = np.dot(d3, W[2].T) * (a2 * (1 - a2))
        d1 = np.dot(d2, W[1].T) * (a1 * (1 - a1))

        gW3 = np.dot(a3.T, d4); gb3 = np.sum(d4, axis=0, keepdims=True) #Gradient W3,b3
        gW2 = np.dot(a2.T, d3); gb2 = np.sum(d3, axis=0, keepdims=True) #Gradient W2,b2
        gW1 = np.dot(a1.T, d2); gb1 = np.sum(d2, axis=0, keepdims=True) #Gradient W1,b1
        gW0 = np.dot(X_train.T, d1); gb0 = np.sum(d1, axis=0, keepdims=True) #Gradient W0,b0

        gradsW = [gW0, gW1, gW2, gW3] #Weight gradient list
        gradsb = [gb0, gb1, gb2, gb3] #Bias gradient list

        #Momentum updates
        for i in range(4):
            vW[i] = beta * vW[i] + gradsW[i]
            vb[i] = beta * vb[i] + gradsb[i]
            W[i] -= lr * vW[i]
            b[i] -= lr * vb[i]

    #Accuracy Evaluation
    def predict(X):  #Helper to predict classes
        a1 = sigmoid(np.dot(X, W[0]) + b[0]) #Layer 1
        a2 = sigmoid(np.dot(a1, W[1]) + b[1]) #Layer 2
        a3 = sigmoid(np.dot(a2, W[2]) + b[2]) #Layer 3
        a4 = softmax(np.dot(a3, W[3]) + b[3]) #Softmax output
        return np.argmax(a4, axis=1) #Class index
    
    train_acc = np.mean(predict(X_train) == np.argmax(Y_train, axis=1)) * 100 #Train accuracy %
    test_acc = np.mean(predict(X_test) == np.argmax(Y_test, axis=1)) * 100 #Test accuracy %
    return train_acc, test_acc #Return accuracies

print("Part F")
partF_dataset_key = cfg_get("partF.dataset", "16_bin") #Dataset key
partF_path = cfg_get(f"paths.datasets.{partF_dataset_key}") #Resolve dataset path
epochs_F = cfg_get("PartF.epochs", 600) #Epoch
lr_F = cfg_get("PartF.learning_rate", 0.1) #Learning rate
beta_max_F = cfg_get("PartF.beta_off_threshold", 0.3) #Stores threshold in beta_max_F
fold_seed = cfg_get("seed.fold_seed", 42) #Fold seed

Xd_F, Yd_F = loadOut_file(partF_path) #Load Dataset
labels_F = np.argmax(Yd_F, axis=1) #Labels from one hot
folds_F  = make_stratified_kfold3(labels_F, seed=fold_seed) #3 startified folds

fold_results_F = []
for k in range(3):  #3 folds same as Part E
    test_idx  = folds_F[k]
    train_idx = np.concatenate([folds_F[i] for i in range(3) if i != k]) #Test indices
    Xtr, Ytr = Xd_F[train_idx], Yd_F[train_idx] #Train data
    Xte, Yte = Xd_F[test_idx],  Yd_F[test_idx] #Test data

    train_acc, test_acc = train_oneSplit_softmax( #Train softmax model
        Xtr, Ytr, Xte, Yte,
        lr=0.05, epochs=600,
        beta_max=0.9, betaOffThreshold=0.15,
        seed=900 + k
    )
    fold_results_F.append((train_acc, test_acc)) #Append results
    print(f"Fold {k+1}/3: Train Acc {train_acc:.2f}% | Test Acc {test_acc:.2f}%")

avg_train_F = np.mean([t for t, _ in fold_results_F]) #Avg train acc across folds
avg_test_F  = np.mean([v for _, v in fold_results_F]) # Avg test acc across folds

#Print results
print(f"Avg Train Acc: {avg_train_F:.2f}%")
print(f"Avg Test Acc: {avg_test_F:.2f}%")

plt.show()