import matplotlib.pyplot as plt
from sklearn.preprocessing import RobustScaler
from imblearn.over_sampling import SMOTE
from .data_exploration import df

smote = SMOTE(sampling_strategy=0.25)

robust_scaler = RobustScaler()


df[['Time', 'Amount']] = robust_scaler.fit_transform(df[['Time', 'Amount']])

X = df.drop('Class',axis=1)
y = df['Class']
X_sampled, y_sampled = smote.fit_resample(X,y)[:2]

def show_sampled_dataset():
    value_counts = y_sampled.value_counts()
    plt.bar(['non fraud cases','fraud cases',], value_counts[:,:,-1])
    plt.title('dataset after oversampling')
    
    plt.savefig('../visualization/oversampled-dataset')
    plt.show()

def main():
    show_sampled_dataset()
if __name__ == "__main__":
    main()
    