import pandas as pd
import matplotlib.pyplot as plt


df = pd.read_csv('../data/creditcard.csv')


print(df.head(15))
print(df.corr())


def print_dataset():
    fig,ax = plt.subplots(figsize=(4,6))
    non_fraud_cases = df[df['Class']==0]
    fraud_cases = df[df['Class']==1]
    ax.bar(['fraud cases','non fraud cases'],[len(fraud_cases),len(non_fraud_cases)])
    ax.set_title('original-dataset')
    plt.savefig('../visualization/original-dataset')
    plt.show()
    """
    Dataset is very unbalanced for fraudulent cases being less than 1 percent.
    """
    
print_dataset()

print(df.describe())
print(df[['Time','Amount']].std())
print(f"\n\nrange for feature Amount: {df['Amount'].min()}, {df['Amount'].max()}")
print(f"\n\nrange for feature Time: {df['Time'].min()}, {df['Time'].max()}")

"""
Amount, and Time values are on the range of extremely different range than others, clearly visible in  descibe function in terms of stds, and  min-max value
"""
