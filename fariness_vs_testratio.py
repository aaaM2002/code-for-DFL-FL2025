import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
import re   


def plot_fairness_vs_test_ratio(csv_files: list, out_dir="fairness_vs_test_ratio_analysis"):

     
    os.makedirs(out_dir, exist_ok=True)

    all_data = []

     
    for file_path in csv_files:
        try:
             
             
            match = re.search(r'testsplit=([\d\.]+)', file_path)
            if not match:
                print(f"Warning: Could not parse 'testsplit' from filename: {file_path}. Skipping.")
                continue

            test_ratio = float(match.group(1))

            df = pd.read_csv(file_path)
             
            fairness_df = df[['round', 'collaborative_fairness']].drop_duplicates().copy()
            fairness_df['Test Ratio'] = test_ratio   
            all_data.append(fairness_df)
            print(f"Successfully processed data for Test Ratio = {test_ratio} from {file_path}")

        except FileNotFoundError:
            print(f"Warning: File not found: {file_path}. Skipping.")
        except Exception as e:
            print(f"An error occurred while processing {file_path}: {e}")

    if not all_data:
        print("Error: No valid data was loaded. Aborting plot generation.")
        return

     
    plot_data = pd.concat(all_data).sort_values(by=['Test Ratio', 'round'])

     
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.figure(figsize=(14, 8))

     
    palette = sns.color_palette("plasma", n_colors=len(plot_data['Test Ratio'].unique()))

    sns.lineplot(
        data=plot_data,
        x='round',
        y='collaborative_fairness',
        hue='Test Ratio',
        style='Test Ratio',   
        palette=palette,
        markers=True,
        markersize=7,
        linewidth=2.5
    )

     
    plt.axhline(y=0, color='black', linestyle='--', linewidth=1.5, alpha=0.7, label='Neutral Correlation')

    plt.title('Impact of Test Ratio on Collaborative Fairness Over Rounds', fontsize=18, fontweight='bold', pad=20)
    plt.xlabel('Round', fontsize=14)
    plt.ylabel('Collaborative Fairness (Correlation)', fontsize=14)
    plt.ylim(-1.05, 1.05)
    plt.legend(title='Test Ratio', fontsize=12, title_fontsize=13)
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)

    plt.tight_layout()
    save_path_line = os.path.join(out_dir, "fairness_vs_test_ratio_lineplot.png")
    plt.savefig(save_path_line, dpi=300)
    plt.close()
    print(f"\n协作公平性趋势对比图已保存至: {save_path_line}")

     
    plt.figure(figsize=(12, 7))

    sns.boxplot(
        data=plot_data,
        x='Test Ratio',
        y='collaborative_fairness',
        palette=palette,
        hue='Test Ratio',   
        legend=False   
    )

     
    sns.stripplot(
        data=plot_data,
        x='Test Ratio',
        y='collaborative_fairness',
        color='black',
        alpha=0.4,
        size=5
    )

    plt.axhline(y=0, color='black', linestyle='--', linewidth=1.5, alpha=0.7)

    plt.title('Overall Distribution of Collaborative Fairness by Test Ratio', fontsize=18, fontweight='bold', pad=20)
    plt.xlabel('Test Ratio', fontsize=14)
    plt.ylabel('Collaborative Fairness (Correlation)', fontsize=14)
    plt.ylim(-1.05, 1.05)

    plt.tight_layout()
    save_path_box = os.path.join(out_dir, "fairness_vs_test_ratio_boxplot.png")
    plt.savefig(save_path_box, dpi=300)
    plt.close()
    print(f"协作公平性分布对比图已保存至: {save_path_box}")


if __name__ == '__main__':
     

     
     
    experiment_files = [

    ]

     
    OUTPUT_DIR = "fairness_vs_test_ratio_analysis"

     
    plot_fairness_vs_test_ratio(csv_files=experiment_files, out_dir=OUTPUT_DIR)

