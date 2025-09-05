import xgboost as xgb
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import precision_recall_curve, average_precision_score
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import StratifiedShuffleSplit, cross_val_score , StratifiedKFold, train_test_split
from preprocessing import df, X_sampled, y_sampled 
import matplotlib.pyplot as plt
import gc

model = xgb.XGBClassifier(
    n_estimators=100,
    tree_method='gpu_hist',  
    max_depth=5,
    random_state=42
) 
def create_plot():
    value_counts = y_sampled.value_counts()
    plt.bar(['non fraud cases','fraud cases'], value_counts)
    plt.title('dataset after oversampling')
    
    plt.savefig('../visualization/oversampled-dataset.png')
    plt.show()
    
def create_score(model):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X_sampled, y_sampled, cv=skf,n_jobs=-1, verbose=2, )
    y_proba = cross_val_predict(model, X_sampled, y_sampled, cv=skf, method='predict_proba') 
    auprc = average_precision_score(y_sampled, y_proba[:, 1])
    precision, recall, thresholds = precision_recall_curve(y_sampled, y_proba[:, 1])
    print(f'precision: {precision}\n, recall: {recall}\n, thresholds {thresholds}\n scores: {scores}')
    del model          
    gc.collect()  
    print(f"AUPRC score for XGBoost is {auprc}")
    return auprc
    

def main():
    create_plot()
    create_score(model)
if __name__ == "__main__":
    main()