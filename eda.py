import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def perform_eda(file_path):
    print("Loading dataset...")
    df = pd.read_csv(file_path)
    
    print("\nDataset Shape:", df.shape)
    
    print("\nFirst 5 rows:")
    print(df.head())
    
    print("\nMissing values:")
    print(df.isnull().sum().sum())
    
    print("\nClass distribution:")
    class_counts = df['Class'].value_counts()
    print(class_counts)
    print("\nPercentage of fraud transactions:", (class_counts[1] / len(df)) * 100, "%")
    
    # Summary statistics
    print("\nSummary statistics for Amount and Time:")
    print(df[['Amount', 'Time']].describe())
    
    # Visualization of Class distribution
    plt.figure(figsize=(8, 6))
    sns.countplot(x='Class', data=df)
    plt.title('Class Distribution (0: No Fraud, 1: Fraud)')
    plt.savefig('class_distribution.png')
    print("\nClass distribution plot saved as 'class_distribution.png'")

    # Correlation matrix
    plt.figure(figsize=(12, 10))
    sns.heatmap(df.corr(), cmap='coolwarm', annot=False)
    plt.title('Correlation Heatmap')
    plt.savefig('correlation_heatmap.png')
    print("Correlation heatmap saved as 'correlation_heatmap.png'")

if __name__ == "__main__":
    perform_eda('c:/fraud-detection/creditcard.csv')
