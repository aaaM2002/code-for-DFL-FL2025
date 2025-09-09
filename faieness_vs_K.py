import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
import re


def plot_fairness_vs_k(csv_files: list, out_dir):

    os.makedirs(out_dir, exist_ok=True)

    all_data = []


    for file_path in csv_files:
        try:

            match = re.search(r'(?:clients|K)=(\d+)', file_path)
            if not match:
                print(f"Warning: Could not parse client number K from filename: {file_path}. Skipping.")
                continue

            k = int(match.group(1))

            df = pd.read_csv(file_path)
            fairness_df = df[['round', 'collaborative_fairness']].drop_duplicates().copy()
            fairness_df['K (Number of Clients)'] = k
            all_data.append(fairness_df)
            print(f"Successfully processed data for K={k} from {file_path}")

        except FileNotFoundError:
            print(f"Warning: File not found: {file_path}. Skipping.")
        except Exception as e:
            print(f"An error occurred while processing {file_path}: {e}")

    if not all_data:
        print("Error: No valid data was loaded. Aborting plot generation.")
        return


    plot_data = pd.concat(all_data).sort_values(by=['K (Number of Clients)', 'round'])

    plt.style.use('seaborn-v0_8-whitegrid')
    plt.figure(figsize=(14, 8))

    palette = sns.color_palette("viridis_r", n_colors=len(plot_data['K (Number of Clients)'].unique()))

    sns.lineplot(
        data=plot_data,
        x='round',
        y='collaborative_fairness',
        hue='K (Number of Clients)',
        style='K (Number of Clients)',  # 同时用样式区分
        palette=palette,
        markers=True,
        markersize=6,
        linewidth=2
    )

    plt.axhline(y=0, color='grey', linestyle='--', linewidth=1.5, label='Neutral Correlation')

    plt.title('Collaborative Fairness vs. Number of Clients (K)', fontsize=18, fontweight='bold', pad=20)
    plt.xlabel('Round', fontsize=14)
    plt.ylabel('Collaborative Fairness (Correlation)', fontsize=14)
    plt.ylim(-1.05, 1.05)
    plt.legend(title='Num Clients (K)', fontsize=12, title_fontsize=13)
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)

    plt.tight_layout()
    save_path_line = os.path.join(out_dir, "fairness_vs_k_lineplot.png")
    plt.savefig(save_path_line, dpi=300)
    plt.close()
    print(f"\n协作公平性趋势对比图已保存至: {save_path_line}")

    plt.figure(figsize=(12, 7))

    sns.boxplot(
        data=plot_data,
        x='K (Number of Clients)',
        y='collaborative_fairness',
        palette=palette,
        hue='K (Number of Clients)',  # 修复Seaborn警告
        legend=False  # 修复Seaborn警告
    )

    sns.stripplot(
        data=plot_data,
        x='K (Number of Clients)',
        y='collaborative_fairness',
        color='black',
        alpha=0.3,
        size=4
    )

    plt.axhline(y=0, color='grey', linestyle='--', linewidth=1.5)

    plt.title('Distribution of Collaborative Fairness Scores by K', fontsize=18, fontweight='bold', pad=20)
    plt.xlabel('Number of Clients (K)', fontsize=14)
    plt.ylabel('Collaborative Fairness (Correlation)', fontsize=14)
    plt.ylim(-1.05, 1.05)

    plt.tight_layout()
    save_path_box = os.path.join(out_dir, "fairness_vs_k_boxplot.png")
    plt.savefig(save_path_box, dpi=300)
    plt.close()
    print(f"协作公平性分布对比图已保存至: {save_path_box}")


if __name__ == '__main__':

    experiment_files = [

    ]

    # 图片输出目录
    OUTPUT_DIR = "pics"

    # 运行主函数
    plot_fairness_vs_k(csv_files=experiment_files, out_dir=OUTPUT_DIR)

