import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os



def create_multi_dataset_contribution_chart(
        cifar10_csv_path,
        cinic10_csv_path,
        mnist_csv_path,    
        out_dir="paper_figures"
):
      
    os.makedirs(out_dir, exist_ok=True)

      
    data_sources = {
        "CIFAR-10": cifar10_csv_path,
        "CINIC-10": cinic10_csv_path,
        "MNIST": mnist_csv_path
    }

    all_data = []

    for dataset_name, path in data_sources.items():
        try:
            df = pd.read_csv(path)
              
            avg_scores = df.groupby('client')['avg_cssv'].mean().reset_index()
            avg_scores['Dataset'] = dataset_name
            all_data.append(avg_scores)
            print(f"Successfully processed data for {dataset_name}.")
        except FileNotFoundError:
            print(f"Warning: Could not find file for {dataset_name} at path: {path}. Skipping.")
            continue

    if not all_data:
        print("Error: No data files were successfully loaded. Aborting plot generation.")
        return

      
    plot_data = pd.concat(all_data)
      
    plot_data['client'] = plot_data['client'] + 1
    plot_data.rename(columns={'client': 'Client ID', 'avg_cssv': 'Contribution Score'}, inplace=True)

      
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.figure(figsize=(14, 8))

      
    palette = {
        "CIFAR-10": "darkorange",
        "CINIC-10": "mediumseagreen",
        "MNIST": "steelblue"
    }

    ax = sns.barplot(
        data=plot_data,
        x='Client ID',
        y='Contribution Score',
        hue='Dataset',
        palette=palette,
        edgecolor='black',
        linewidth=1.2    
    )

      
    plt.title('Model Similarity Score Across Datasets', fontsize=18, fontweight='bold', pad=20)
    plt.ylabel('Average Contribution Score', fontsize=14)
    plt.xlabel('Client ID', fontsize=14)
    plt.ylim(0, 1.05)    

      
    plt.legend(
        title='Dataset',
        fontsize=12,
        title_fontsize=13,
        bbox_to_anchor=(1.02, 1),    
        loc='upper left'
    )

      
      
      
      
      
      
      
      
      
      
      
      
      
      

      
    plt.tight_layout(rect=[0, 0, 0.9, 1])    

      
    save_path = os.path.join(out_dir, "multi_dataset_contribution_comparison.png")
    plt.savefig(save_path, dpi=300)    
    plt.close()

    print(f"\n多数据集贡献度对比图已成功保存至: {save_path}")


if __name__ == '__main__':
      

      
      
    CIFAR10_CSV = ""

      
    CINIC10_CSV = ""

      
    MNIST_CSV = ""

      
    OUTPUT_DIR = "pics"

      
    create_multi_dataset_contribution_chart(
        cifar10_csv_path=CIFAR10_CSV,
        cinic10_csv_path=CINIC10_CSV,
        mnist_csv_path=MNIST_CSV,
        out_dir=OUTPUT_DIR
    )

