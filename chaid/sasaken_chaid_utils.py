# モジュール
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
import japanize_matplotlib
import itertools
from graphviz import Digraph
from graphviz import Graph
from scipy.stats import chi2_contingency
import seaborn as sns
import os
from PIL import Image
import shutil
import os

def generate_demo_data():
    '''
    デモデータの作成
    '''
    df = sns.load_dataset("titanic").copy()

    # PassengerId を付与
    df.insert(0, "PassengerId", df.index)

    # 必要カラムだけ抽出して Kaggle 風にリネーム
    df = df.rename(columns={
        "survived": "Survived",
        "sex": "Sex",
        "age": "Age",
        "sibsp": "SibSp",
        "parch": "Parch",
        "fare": "Fare",
        "embarked": "Embarked",
    })[["Survived", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]]

    # chaidは欠損値対応ができないため、欠損行をまとめて削除
    df = df.dropna(subset=["Age", "Embarked"])

    return df

def check_df_isnull(df):
    '''dfに欠損値があるかを判定する'''
    if df.isnull().values.any():
        missing_columns_list = list(df.columns[df.isnull().any()])
        raise AssertionError('\ndf内に欠損があります。sasaken_chaidでは欠損があるデータを扱うことはできません。\n欠損データ所持カラム: {}'.format(missing_columns_list))
    else:
        print('OK: df内に欠損はありません。sasaken_chaidを実施することができます。')

def check_df_dtype(df):
    '''dfにint・float・category以外の型カラムがあるかを判定する'''
    no_numeric_or_no_category_columns_list = list(df.select_dtypes(exclude=['int', 'float', 'category']).columns)
    if len(no_numeric_or_no_category_columns_list) > 0:
        raise AssertionError('\nNG: df内に[int・float・category]以外の型のカラムがあります。sasaken_chaidではそれらを扱うことはできません。\n該当カラム: {}\nastypeで変換を行うなどの処理を行ってください'.format(no_numeric_or_no_category_columns_list))
    else:
        print('OK: df内には[int・float・category]の型のカラムしかありません。sasaken_chaidを実施することができます。')

def check_ob_column(df, ob_column):
    '''目的変数が0・1の2値カラムになっているか確認を行う'''
    # あるかどうかチェック
    if ob_column not in df.columns:
        raise AssertionError(f'\n`{ob_column}` が df に存在しません。')
    # int/floatかどうかチェック
    if not pd.api.types.is_numeric_dtype(df[ob_column]):
        raise AssertionError(f"`{ob_column}` は数値型(int/float)ではありません。数値型(int/float)にastypeしてください。")

    unique_values = np.array(df[ob_column].unique())
    # 順番が [1,0] でもOKにするため sort して比較
    if np.array_equal(np.sort(unique_values), np.array([0, 1])):
        print('OK: ob_columnは想定通りの値が格納されていることを確認しました。')
    else:
        raise AssertionError('NG: ob_columnは想定外値が格納されていることを確認しました。0・1の2値が格納されるように修正してください。')

def get_columns(df, ob_column):
    '''目的変数を示すカラムを指定し、説明変数を示すカラムのリストを得る'''
    ex_columns_list = df.drop(columns=[ob_column]).columns.to_list()
    return ob_column, ex_columns_list

def assert_segment(df, ex_columns_list, segment_default=20):
    '''
    ex_columns_list 内のカテゴリ列について、ユニーク数が segment_default を超えるものを検知して警告する。
    sasaken_chaid の segment デフォルト値（例: 20）よりカテゴリ水準が多いと、segmentの指定が必要になるため注意喚起する。
    '''
    count = 0
    for ex_column in ex_columns_list:
        if pd.api.types.is_categorical_dtype(df[ex_column]):
            n_unique = df[ex_column].nunique(dropna=True)
            if n_unique > segment_default:
                print('WARNING: カテゴリ変数の水準数が segment_default を超えています。\nsasaken_chaid 実行時に segment を増やすことを検討してください。')
                print(f'該当カラム: {ex_column}')
                print(f'水準数: {n_unique} (segment_default: 20)')
                count += 1
    if count == 0:
        print('OK: ex_columns_list 内のカテゴリ列の水準数に異常なし')

def return_split_df(df, ex_column, ob_column, total_uu):
    '''
    説明変数で集約したdfを得る
    ex_column | uu(分母がtotal_uu) | uu_ratio | uu_0 | uu_1 | uu_0_ratio | uu_1_ratio
    '''
    agg = (
    df.groupby(ex_column, observed=True)[ob_column]
      .agg(uu="size", uu_1="sum")
      .reset_index()
    )
    agg["uu_ratio"] = agg["uu"] / total_uu
    agg["uu_0"] = agg["uu"] - agg["uu_1"]
    agg["uu_1_ratio"] = agg["uu_1"] / agg["uu"]
    agg["uu_0_ratio"] = agg["uu_0"] / agg["uu"]
    split_df = agg[[ex_column, "uu", "uu_ratio", "uu_0", "uu_1", "uu_0_ratio", "uu_1_ratio"]]
    
    return split_df

def calc_chi2_categorical_feature(df, ex_column, ob_column, total_uu, alpha=0.05):
    '''
    カテゴリ型の説明変数に対して、χ2乗値を得る
    '''
    # 説明変数で集約したdfを得る
    # ex_column | uu(分母がtotal_uu) | uu_ratio | uu_0 | uu_1 | uu_0_ratio | uu_1_ratio
    split_df = return_split_df(df=df, ex_column=ex_column, ob_column=ob_column, total_uu=total_uu)
    chi2, p, dof, expected = chi2_contingency(split_df[['uu_0', 'uu_1']], correction=False)
    # P値が有意水準を上回る場合はχ2乗値は-1であったとする
    if p >= alpha:
        chi2 = -1
    return chi2, split_df

def calc_chi2_numeric_feature(df, ex_column, ob_column, total_uu, alpha=0.05, segment=20, uu_ratio_thres=0.1, max_node_num=5):
    '''
    int or float型の説明変数に対して、χ2乗値を得る
    '''
    # 説明変数で集約したdfを得る
    # ex_column | uu(分母がtotal_uu) | uu_ratio | uu_0 | uu_1 | uu_0_ratio | uu_1_ratio
    split_df = return_split_df(df=df, ex_column=ex_column, ob_column=ob_column, total_uu=total_uu)
    # int or float型の説明変数のバラエティがsegment(default20)よりも多い場合
    if len(split_df) > segment:
        # 20個のセグメントに分割(qcut)
        split_df['band_number'] = pd.qcut(split_df[ex_column], segment, labels=False)
        agg_by_band_df = (
            split_df
            .groupby("band_number", observed=True)
            .agg(
                band_min=(ex_column, "min"),
                band_max=(ex_column, "max"),
                uu=("uu", "sum"),
                uu_1=("uu_1", "sum"),
            )
            .reset_index()
            .sort_values("band_number")
        )
        agg_by_band_df["uu_0"] = agg_by_band_df["uu"] - agg_by_band_df["uu_1"]
        agg_by_band_df["uu_ratio"] = agg_by_band_df["uu"] / total_uu
        agg_by_band_df["uu_1_ratio"] = agg_by_band_df["uu_1"] / agg_by_band_df["uu"]
        agg_by_band_df["uu_0_ratio"] = agg_by_band_df["uu_0"] / agg_by_band_df["uu"]
        numeric_split_df = agg_by_band_df[['band_min', 'band_max', 'uu', 'uu_ratio', 'uu_0', 'uu_1', 'uu_0_ratio', 'uu_1_ratio']]

    elif len(split_df) <= segment:
        # int or float型の説明変数のバラエティがsegment(default20)よりも少ない場合は、band_min=band_maxとし、今後の処理のためにsegmentよりも多い場合とdfの平仄を揃える
        agg_by_band_df = split_df.copy()
        agg_by_band_df['band_min'] = split_df[ex_column]
        agg_by_band_df['band_max'] = split_df[ex_column]
        numeric_split_df = agg_by_band_df[['band_min', 'band_max', 'uu', 'uu_ratio', 'uu_0', 'uu_1', 'uu_0_ratio', 'uu_1_ratio']]

    else:
        print('想定外の事象発生、len(split_df)とsegmentの整合を要確認のこと')

    # ノード分割パターンを得る：区切り位置をリストで取得する
    split_pattern_list = []
    lis = list(range(1, len(numeric_split_df)))
    # しきり場所リストを生成
    for le in list(range(1, max_node_num)): # 2(仕切りが1個)~[max_node_num]個(仕切りが[max_node_num-1]個)のノードに分かれるように調整
        split_pattern_list += [pair for pair in itertools.combinations(lis, le)]

    chi2_list = []
    numeric_split_merge_df_list = []
    # しきり場所リストに基づいて、numeric_split_dfを区間分割し、区間ごとのUU比率が閾値(default10%)を上回っているものを選抜する
    for split_pattern in split_pattern_list:
        uu_ratio_array = np.array(numeric_split_df['uu_ratio'])
        uu_ratio_split_array = np.array_split(uu_ratio_array, np.array(split_pattern))
        sum_uu_ratio_array = [np.sum(uu_ratio) for uu_ratio in uu_ratio_split_array]

        if min(sum_uu_ratio_array) < uu_ratio_thres: # 既定のUU比率より低い場合はその分割パターンに対して計算を行わない
            continue

        numeric_split_merge_df = pd.DataFrame([])
        # band
        band_min_array = np.array([band_min[0]  for band_min in np.array_split(np.array(numeric_split_df['band_min']), np.array(split_pattern))])
        band_max_array = np.array([band_max[-1] for band_max in np.array_split(np.array(numeric_split_df['band_max']), np.array(split_pattern))])
        numeric_split_merge_df[f'{ex_column}_band_min'] = band_min_array
        numeric_split_merge_df[f'{ex_column}_band_max'] = band_max_array
        # uu
        target_column = 'uu'
        _array = np.array(numeric_split_df[target_column])
        _split_array = np.array_split(_array, np.array(split_pattern))
        sum_array = [np.sum(uu) for uu in _split_array]
        numeric_split_merge_df[target_column] = sum_array
        # uu_ratio
        target_column = 'uu_ratio'
        _array = np.array(numeric_split_df[target_column])
        _split_array = np.array_split(_array, np.array(split_pattern))
        sum_array = [np.sum(uu) for uu in _split_array]
        numeric_split_merge_df[target_column] = sum_array
        # uu_0
        target_column = 'uu_0'
        _array = np.array(numeric_split_df[target_column])
        _split_array = np.array_split(_array, np.array(split_pattern))
        sum_array = [np.sum(uu) for uu in _split_array]
        numeric_split_merge_df[target_column] = sum_array
        # uu_1
        target_column = 'uu_1'
        _array = np.array(numeric_split_df[target_column])
        _split_array = np.array_split(_array, np.array(split_pattern))
        sum_array = [np.sum(uu) for uu in _split_array]
        numeric_split_merge_df[target_column] = sum_array
        # uu_0_ratio・uu_1_ratio
        numeric_split_merge_df['uu_0_ratio'] = numeric_split_merge_df['uu_0'] / numeric_split_merge_df['uu']
        numeric_split_merge_df['uu_1_ratio'] = numeric_split_merge_df['uu_1'] / numeric_split_merge_df['uu']

        # χ2乗値計算
        chi2, p, dof, expected = chi2_contingency(numeric_split_merge_df[['uu_0', 'uu_1']], correction=False)
        # P値が有意水準を上回る場合はχ2乗値は-1であったとする
        if p >= alpha:
            chi2 = -1

        chi2_list.append(chi2)
        numeric_split_merge_df_list.append(numeric_split_merge_df)

    # χ2乗値の最大値とその時のnumeric_split_merge_dfを得る
    chi2 = max(chi2_list)
    numeric_split_merge_df = numeric_split_merge_df_list[chi2_list.index(chi2)]

    return chi2, numeric_split_merge_df

def make_image_folder():
    '''画像を一時的に保存するためのフォルダを作成する関数'''
    try:
        os.mkdir('tmp_image_for_chaid')
    except:
         print('画像を一時的作成用フォルダはすでに作成済')

def delete_image_folder():
    '''pngファイルをフォルダごと削除'''
    try:
        shutil.rmtree('tmp_image_for_chaid')
    except:
        raise AssertionError('画像保存用のフォルダの削除に失敗しました。')

def draw_node(G, node_no, df, ob_column):
    '''nodeのグラフを描画し、G.nodeとして得る'''
    x_axis = ['0', '1']
    plt.rcParams["font.size"] = 8
    fig = plt.figure(figsize = (2, 2))
    ax = fig.add_subplot(1,1,1)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    uu_ratio_array = df[ob_column].value_counts(normalize=True).reindex([0, 1], fill_value=0).to_numpy()
    bars = ax.bar(x_axis, uu_ratio_array, color=['#B8D0ED', '#1D3D5E'])
    bar_colors = ['black', 'white']
    c_no = 0
    for bar in bars:
        data = uu_ratio_array[c_no]
        ax.text(
            bar.get_x() + bar.get_width() / 2,  # X位置
            bar.get_height() / 2,  # Y位置
            f'{data:.2f}',  # ラベルのテキスト
            ha='center', va='center', fontsize=12, color=bar_colors[c_no]  # テキストのスタイル
        )
        c_no += 1
    plt.title('node {}'.format(node_no))
    plt.savefig('tmp_image_for_chaid/node_{}_test.png'.format(node_no), dpi=150)
    plt.close()
    G.node('node_{}_graph'.format(node_no), '', image='node_{}_test.png'.format(node_no), shape='square')

def set_node_0(G, df, ob_column, node_no=0):
    # UU
    node_0_uu = len(df)
    G.node('node_0_uu', f'UU：{node_0_uu:,.0f}', fontsize='24')
    # グラフ描画
    draw_node(G=G, node_no=node_no, df=df, ob_column=ob_column)
    # node_0_uuとnode_0_graphを繋ぐ
    G.edge('node_0_uu', 'node_0_graph', color='gray')


def calculate_chi2_and_split_df(
        df,
        ob_column,
        ex_column,
        total_uu,
        max_node_num   =  7   , # 決定木のノード数の最大値: 大きいほどより閾値が正確に求められるが、計算コストが高くなる
        p_condition    =  0.05, # χ2乗検定における有意水準
        uu_ratio_thres =  0.1 , # 各ノードにおけるUU比率の最小値、各ノードの規模感を担保するために使用する
        segment        = 20     # 数字のバラエティが多いかどうか判定するための閾値、この値よりもカテゴリ変数のバラエティが多い場合は使用不可
    ):
    '''χ2乗値とp値を計算する'''
    try:
        _split_df = return_split_df(df=df, ex_column=ex_column, ob_column=ob_column, total_uu=total_uu)
        
        # 説明変数がカテゴリ型の時
        if pd.api.types.is_categorical_dtype(df[ex_column]):
            if len(_split_df) > segment:
                raise AssertionError('カテゴリ変数のバラエティが設定ノード数より多い可能性があります。設定ノード数を増やしてください')
            # ノード分割パターンを得る：区切り位置をリストで取得する
            split_pattern_list = []
            lis = list(range(1, len(_split_df)))
            # しきり場所リストを生成
            for le in list(range(1, max_node_num)): # 2~[max_node_num]個のノードに分かれるように調整
                split_pattern_list += [pair for pair in itertools.combinations(lis, le)]
            
            chi2_list = []
            df_list = []
            p_list = []                
            split_df = _split_df.rename(columns={ex_column:'node_name'})        
            chi2, p, dof, expected = chi2_contingency(split_df[['uu_0', 'uu_1']], correction=False)
            chi2_list.append(chi2)
            p_list.append(p)
            df_list.append(split_df)        
            # 有意水準を満たすリストのみ抽出
            _chi2_list = [chi2 for chi2,p in zip(chi2_list, p_list) if p<p_condition]
            chi2_list = _chi2_list if _chi2_list else [0] # 有意水準を満たすχがない場合、0を入れる
            _df_list = [df for df,p in zip(df_list, p_list) if p<p_condition]
            df_list = _df_list if _df_list else [0] # 有意水準を満たすdfがない場合、0を入れる
            _new_p_list = [p for p in p_list if p<p_condition]
            new_p_list = _new_p_list if _new_p_list else [0] # 有意水準を満たすpがない場合、0を入れる
            # カイ2乗値が最大となるインデックスを抽出
            target_index = chi2_list.index(max(chi2_list))
            split_df = df_list[target_index]
            chi2 = chi2_list[target_index]
    
        # 説明変数が連続型かつバラエティが指定の値（segment）より少ない時
        elif (pd.api.types.is_integer_dtype(df[ex_column]) or pd.api.types.is_float_dtype(df[ex_column])) and len(_split_df)<=segment:
            # ノード分割パターンを得る：区切り位置をリストで取得する
            split_pattern_list = []
            lis = list(range(1, len(_split_df)))        
            # しきり場所リストを生成
            for le in list(range(1, max_node_num)): # 2~[max_node_num]個のノードに分かれるように調整
                split_pattern_list += [pair for pair in itertools.combinations(lis, le)]
            
            passed_split_pattern_list = []
            chi2_list = []
            df_list = []
            p_list = []        
            for split_pattern in split_pattern_list:
                uu_ratio_array = np.array(_split_df['uu_ratio'])
                uu_ratio_split_array = np.array_split(uu_ratio_array, np.array(split_pattern))
                sum_uu_ratio_array = [np.sum(uu_ratio) for uu_ratio in uu_ratio_split_array]
                if min(sum_uu_ratio_array) < uu_ratio_thres: # 既定のUU比率より低い場合はその分割パターンに対して計算を行わない
                    continue
                
                split_df = pd.DataFrame([])
                # node_name
                _values = np.array(_split_df[ex_column])
                _values_split_array = np.array_split(_values, np.array(split_pattern))
                node_names = ['{start}~{end}'.format(start=arr[0], end=arr[-1]) if arr[0] != arr[-1] else '{}'.format(arr[0]) for arr in _values_split_array]
                split_df['node_name'] = node_names
                
                uu_array = np.array(_split_df['uu'])
                uu_split_array = np.array_split(uu_array, np.array(split_pattern))
                sum_uu_array = [np.sum(uu) for uu in uu_split_array]
                split_df['uu'] = sum_uu_array
                split_df['uu_ratio'] = sum_uu_ratio_array
                
                uu_0_array = np.array(_split_df['uu_0'])
                uu_0_split_array = np.array_split(uu_0_array, np.array(split_pattern))
                sum_uu_0_array = [np.sum(uu_0) for uu_0 in uu_0_split_array]
                split_df['uu_0'] = sum_uu_0_array
                
                uu_1_array = np.array(_split_df['uu_1'])
                uu_1_split_array = np.array_split(uu_1_array, np.array(split_pattern))
                sum_uu_1_array = [np.sum(uu_1) for uu_1 in uu_1_split_array]
                split_df['uu_1'] = sum_uu_1_array
    
                chi2, p, dof, expected = chi2_contingency(split_df[['uu_0', 'uu_1']], correction=False)
                chi2_list.append(chi2)
                p_list.append(p)
                passed_split_pattern_list.append(split_pattern_list)
                df_list.append(split_df)
    
            # 有意水準を満たすリストのみ抽出
            _chi2_list = [chi2 for chi2,p in zip(chi2_list, p_list) if p<p_condition]
            chi2_list = _chi2_list if _chi2_list else [0] # 有意水準を満たすχがない場合、0を入れる
            _df_list = [df for df,p in zip(df_list, p_list) if p<p_condition]
            df_list = _df_list if _df_list else [0] # 有意水準を満たすdfがない場合、0を入れる
            _new_p_list = [p for p in p_list if p<p_condition]
            new_p_list = _new_p_list if _new_p_list else [0] # 有意水準を満たすpがない場合、0を入れる
            # カイ2乗値が最大となるインデックスを抽出
            target_index = chi2_list.index(max(chi2_list))
            split_df = df_list[target_index]
            chi2 = chi2_list[target_index]
    
        # 説明変数が連続型かつバラエティが指定の値（segment）より多い時
        elif (pd.api.types.is_integer_dtype(df[ex_column]) or pd.api.types.is_float_dtype(df[ex_column])) and len(_split_df) > segment:
            # 数字のバラエティが多い場合は、既定の数にまとめる
            _split_df['{}_band'.format(ex_column)] = pd.qcut(_split_df[ex_column], segment, labels=False)
            __split_df = pd.DataFrame([])
            __split_df = _split_df.groupby('{}_band'.format(ex_column)).min()[ex_column].reset_index().rename(columns={ex_column:'{}_min'.format(ex_column)})
            __split_df['{}_max'.format(ex_column)] = _split_df.groupby('{}_band'.format(ex_column)).max()[ex_column]
            __split_df['uu'] = _split_df.groupby('{}_band'.format(ex_column)).sum()['uu']
            __split_df['uu_ratio'] = _split_df.groupby('{}_band'.format(ex_column)).sum()['uu_ratio']
            __split_df['uu_0'] = _split_df.groupby('{}_band'.format(ex_column)).sum()['uu_0']
            __split_df['uu_1'] = _split_df.groupby('{}_band'.format(ex_column)).sum()['uu_1']
            _split_df = __split_df.copy()
            _split_df
            
            # ノード分割パターンを得る：区切り位置をリストで取得する
            split_pattern_list = []
            lis = list(range(1, len(_split_df)))
            # しきり場所リストを生成
            for le in list(range(1, max_node_num)): # 2~[max_node_num]個のノードに分かれるように調整
                split_pattern_list += [pair for pair in itertools.combinations(lis, le)]
            
            passed_split_pattern_list = []
            chi2_list = []
            df_list = []
            p_list = []
            for split_pattern in split_pattern_list:
                uu_ratio_array = np.array(_split_df['uu_ratio'])
                uu_ratio_split_array = np.array_split(uu_ratio_array, np.array(split_pattern))
                sum_uu_ratio_array = [np.sum(uu_ratio) for uu_ratio in uu_ratio_split_array]
                if min(sum_uu_ratio_array) < uu_ratio_thres: # 既定のUU比率より低い場合はその分割パターンに対して計算を行わない
                    continue
                
                split_df = pd.DataFrame([])
                # node_name
                _min = _split_df['{}_min'.format(ex_column)].values
                _max = _split_df['{}_max'.format(ex_column)].values
                _min_split_array = np.array_split(_min, np.array(split_pattern))
                _max_split_array = np.array_split(_max, np.array(split_pattern))
                node_names = [
                    '{start}~{end}'.format(start=_min_arr[0], end=_max_arr[-1])
                    if _min_arr[0] != _min_arr[-1] 
                    else '{start}~{end}'.format(start=_min_arr[0], end=_max_arr[0]) for (_min_arr, _max_arr) in zip(_min_split_array, _max_split_array)
                ]
                split_df['node_name'] = node_names
                
                uu_array = np.array(_split_df['uu'])
                uu_split_array = np.array_split(uu_array, np.array(split_pattern))
                sum_uu_array = [np.sum(uu) for uu in uu_split_array]
                split_df['uu'] = sum_uu_array
                split_df['uu_ratio'] = sum_uu_ratio_array
                
                uu_0_array = np.array(_split_df['uu_0'])
                uu_0_split_array = np.array_split(uu_0_array, np.array(split_pattern))
                sum_uu_0_array = [np.sum(uu_0) for uu_0 in uu_0_split_array]
                split_df['uu_0'] = sum_uu_0_array
                
                uu_1_array = np.array(_split_df['uu_1'])
                uu_1_split_array = np.array_split(uu_1_array, np.array(split_pattern))
                sum_uu_1_array = [np.sum(uu_1) for uu_1 in uu_1_split_array]
                split_df['uu_1'] = sum_uu_1_array
                
                chi2, p, dof, expected = chi2_contingency(split_df[['uu_0', 'uu_1']], correction=False)
                chi2_list.append(chi2)
                p_list.append(p)
                passed_split_pattern_list.append(split_pattern_list)
                df_list.append(split_df)
                
            # 有意水準を満たすリストのみ抽出
            _chi2_list = [chi2 for chi2,p in zip(chi2_list, p_list) if p<p_condition]
            chi2_list = _chi2_list if _chi2_list else [0] # 有意水準を満たすχがない場合、0を入れる
            _df_list = [df for df,p in zip(df_list, p_list) if p<p_condition]
            df_list = _df_list if _df_list else [0] # 有意水準を満たすdfがない場合、0を入れる
            _new_p_list = [p for p in p_list if p<p_condition]
            new_p_list = _new_p_list if _new_p_list else [0] # 有意水準を満たすpがない場合、0を入れる
            # カイ2乗値が最大となるインデックスを抽出
            target_index = chi2_list.index(max(chi2_list))
            split_df = df_list[target_index]
            chi2 = chi2_list[target_index]
        
        else:
            raise AssertionError('想定外の形式を持つdfが入力された可能性があります。前処理が行われているかを再度確認してください。')
            
    except:
        raise AssertionError('想定外の形式を持つ値が入力された可能性があります。入力した変数を再度確認してください。')
        
    return chi2, split_df

def set_split(split_feature, df, ob_column, G, split_no, upper_node_no, node_no, split_feature_chi2, split_df):
    # 第N分岐のオブジェクト生成
    G.node('split_{}'.format(split_no), f'{split_feature}\nχ2乗値:{split_feature_chi2:,.0f}', fontsize='24')
    # 上位ノードと第N分岐のオブジェクトを繋ぐ
    G.edge('node_{}_graph'.format(upper_node_no), 'split_{}'.format(split_no), color='gray')

    # 描画
    for index in split_df.index:
        node_no += 1
        uu = split_df['uu'][index]
        uu_ratio = split_df['uu_ratio'][index]

        if pd.api.types.is_numeric_dtype(df[split_feature]):
            feature_value_min = split_df[split_feature+'_band_min'][index]
            feature_value_max = split_df[split_feature+'_band_max'][index]
            if feature_value_min == feature_value_max:
                G.node('node_{}_info'.format(node_no), f'{feature_value_min}\nUU:{uu:,.0f}\nUU比率:{uu_ratio:.2f}')
            else:
                G.node('node_{}_info'.format(node_no), f'{feature_value_min}~{feature_value_max}\nUU:{uu:,.0f}\nUU比率:{uu_ratio:.2f}')
            G.edge('split_{}'.format(split_no), 'node_{}_info'.format(node_no), color='gray')
            _df = df[(df[split_feature]>=feature_value_min)&(df[split_feature]<=feature_value_max)]
        else:
            feature_value = split_df[split_feature][index]
            G.node('node_{}_info'.format(node_no), f'{feature_value}\nUU:{uu:,.0f}\nUU比率:{uu_ratio:.2f}')
            G.edge('split_{}'.format(split_no), 'node_{}_info'.format(node_no), color='gray')
            _df = df[df[split_feature]==feature_value]
        draw_node(G=G, node_no=node_no, df=_df, ob_column=ob_column)
        G.edge('node_{}_info'.format(node_no), 'node_{}_graph'.format(node_no), color='gray')
    





