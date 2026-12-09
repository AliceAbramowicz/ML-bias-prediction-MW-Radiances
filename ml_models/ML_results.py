import sys
import getopt
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
from sklearn.preprocessing import StandardScaler
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import json

import xgboost as xgb

root = "/perm/nld3863/ML-bias-prediction-MW-Radiances/datasets/final_df"
suffix = ""

X_train = pd.read_csv(f"{root}/X_train_stats_scaled.csv")
X_val = pd.read_csv(f"{root}/X_val_stats_scaled.csv")
X_test = pd.read_csv(f"{root}/X_test_stats_scaled.csv")
y_train_sc = pd.read_csv(f"{root}/y_train_stats_scaled.csv")
y_val_sc = pd.read_csv(f"{root}/y_val_stats_scaled.csv")
y_test_sc = pd.read_csv(f"{root}/y_test_stats_scaled.csv")
y_train = pd.read_csv(f"{root}/y_train_stats.csv")
y_val = pd.read_csv(f"{root}/y_val_stats.csv")
y_test = pd.read_csv(f"{root}/y_test_stats.csv")

def usage():
    print("Options:")
    print(" -m <model> : model (RF, AB, XGB, NN)")
    print(" -s <True/False> : are your results scaled?")
    print(" -f <True/False> : show feature importance?")
    print(" -c <True/False> : show plots per sensor?")
    print(" -S <True/False> : plot results colored per satellite?")
    print(" -h : help")

# defaults
scaled = True
show_feature_imp = False
show_sat_plot = False
show_biaspred_plot = True
show_per_sensor_plot = True
show_sensor_plot = True
model = None

def str_to_bool(x):
    return str(x).lower() in ("true", "1", "yes", "y")

try:
    opts, args = getopt.getopt(sys.argv[1:], "m:s:f:c:S:h")
except getopt.GetoptError as err:
    print(str(err))
    usage()
    sys.exit(1)

for opt, arg in opts:
    if opt == '-h':
        usage()
        sys.exit(0)
    elif opt == '-m':
        model = arg
    elif opt == '-s':
        scaled = str_to_bool(arg)
    elif opt == '-f':
        show_feature_imp = str_to_bool(arg)
    elif opt == '-S':
        show_sat_plot = str_to_bool(arg)
    elif opt == '-c':
        show_per_sensor_plot = str_to_bool(arg)

if model == "DUMMY":
    print("No model specified, try -h for more info")
    sys.exit(1)

pickle_file = f"{model}/{model}_results{suffix}.pkl"
search_file = f"{model}/{model}_search{suffix}.pkl"

with open(pickle_file, 'rb') as f:
    results_dict = pickle.load(f)
    print(f"{pickle_file}: \n{results_dict}")

with open(search_file, 'rb') as f:
    search_dict = pickle.load(f)
    print(f"{search_file}: \n{search_dict}")

if scaled == True:
    y_test_scaled = np.asarray(y_test_sc).reshape(-1, 1)
    with open(f"{root}/scaler_y.json") as fh:
        sc = json.load(fh)
    y_test = np.ravel(y_test_sc) * sc["scale"] + sc["mean"]
    y_pred = np.ravel(results_dict["y_pred_scaled"]) * sc["scale"] + sc["mean"]
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print('r2:', r2)
    print('mse:', mse)

elif scaled == False:
    y_train = np.ravel(y_train)
    y_test = np.ravel(y_test)
    mse = results_dict["mse"]
    r2 = results_dict["r2"]
    print('r2:', r2)
    print('mse:', mse)
    y_pred = results_dict["y_pred"]

# print(f"{model}'s params:")
# print(pickle.load(open(f"{model}/{model}_search{suffix}.pkl","rb"))["best_params"])

# ====================================
### CATEGORIES BASELINE
# ====================================
def labels_from_onehot(df, prefix):
    cols = [c for c in df.columns if c.startswith(prefix)]
    return df[cols].idxmax(axis=1).astype(str)

def make_key(df):
    return (labels_from_onehot(df, "pred_id_") + "|" +
            labels_from_onehot(df, "sat_") + "|" +
            labels_from_onehot(df, "sensor_") + "|" +
            labels_from_onehot(df, "channel_"))

key_train = pd.Series(make_key(X_train).to_numpy())
key_test  = pd.Series(make_key(X_test).to_numpy())


# change pandas display settings to show all rows/columns
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)

cnt_train = key_train.value_counts()
cnt_test = key_test.value_counts()

print(f"{len(cnt_train)} train groups, {len(cnt_test)} test groups") # 355 train groups, 132 test groups

summary = pd.DataFrame({"n_train": cnt_train, "n_test": cnt_test}).fillna(0).astype(int)
print("\n" + summary.sort_values("n_test", ascending=False).to_string())

y_tr = pd.Series(np.ravel(y_train)) # change type because data must be 1D
y_te = np.ravel(y_test)

# group means from training only
grp_mean = y_tr.groupby(key_train).mean()
grp_mean_comparison = key_test.map(grp_mean).fillna(y_tr.mean()).to_numpy()

unseen = key_test.isin(grp_mean.index).eq(False).sum()
print(f"test rows in groups unseen during training: {unseen}/{len(y_te)} --> fill with mean from training: {y_tr.mean()}")

print(f"group-mean R2 : {r2_score(y_te, grp_mean_comparison):.4f}")
print(f"group-mean MSE : {mean_squared_error(y_te, grp_mean_comparison):.4f}")
print(f"{model} R2 : {r2:.4f}")
print(f"{model} MSE : {mse:.4f}")

oracle = y_tr.groupby(key_train).mean()          # same thing, but...
te = pd.DataFrame({"y": y_te, "g": key_test})
oracle_pred = te.groupby("g")["y"].transform("mean").to_numpy()   # TEST group means

print(f"oracle group-mean R2 (ceiling for any group-constant model): "
      f"{r2_score(y_te, oracle_pred):.4f}")
print(f"within-group variance fraction: "
      f"{((y_te - oracle_pred)**2).sum() / ((y_te - y_te.mean())**2).sum():.4f}")

# # skill beyond the group-mean table (1 - SSE_model / SSE_grp_mean_comparison)
skill = 1 - ((y_test - y_pred) ** 2).sum() / ((y_test - grp_mean_comparison) ** 2).sum()
print(f"skill score vs group-mean table: {skill:.4f}")

# # per-group breakdown: ML model VS each group's own mean
res = pd.DataFrame({"y": y_test, "pred": y_pred, "g": key_test})
within = (res.groupby("g")
             .apply(lambda d: pd.Series({
                 "n": len(d),
                 "r2_within": 1 - ((d.y - d.pred) ** 2).sum() /
                                  ((d.y - d.y.mean()) ** 2).sum()
             }), include_groups=False)
             .query("n > 500")
             .sort_values("r2_within"))
print(within.head(15))
print(f"\ngroups with r2_within <= 0: {(within.r2_within <= 0).sum()}/{len(within)}")
print(f"median r2_within: {within.r2_within.median():.4f}")

# ====================================
### FEATURE IMPORTANCE PLOT:
# ====================================
if show_feature_imp:
    if model == 'XGB':
        booster = xgb.Booster()
        booster.load_model(f"{model}/{model}_model.json")
        cols = X_test.columns
        XGB_imp = pd.Series(booster.get_score(importance_type="total_gain")).reindex(cols, fill_value=0.0)
        XGB_imp /= XGB_imp.sum() 
        top = XGB_imp.nlargest(25)
        plt.barh(top.index.astype(str), top.values)
        plt.xlabel("feature importance")
        plt.title(f"{model}: Feature Importance")
        plt.tight_layout()
        plt.show()
        plt.savefig(f'{model}/figures/{model}_feature_importance{suffix}.png')
        plt.close()
    
        for t in ["gain", "total_gain", "weight", "cover"]:
            imp = pd.Series(booster.get_score(importance_type=t))
            imp = imp.reindex(X_test.columns, fill_value=0.0)   # unused features are omitted
            print(t, imp.sort_values(ascending=False).head(10), sep="\n\n", end="\n\n")

        # def group_of(f):
        #     if f.startswith("anchor_"): return "atmospheric_state"
        #     if "fg_depar" in f: return "fg_departure_stats"
        #     if "obs" in f: return "obs_stats"
        #     if f.startswith(("time_", "cycle_")): return "temporal"
        #     if f.startswith("channel_"): return "channel_id"
        #     if f.startswith(("sat_", "sensor_")): return "platform_id"
        #     if f.startswith("pred_id_"): return "predictor_id"
        #     return "metadata" # ndata, npred, predmean

        # tg = pd.Series(booster.get_score(importance_type="total_gain")).reindex(X_test.columns, fill_value=0)
        # print((tg.groupby(group_of).sum() / tg.sum()).sort_values(ascending=False))

        # contribs = booster.predict(xgb.DMatrix(X_test), pred_contribs=True)
        # shap_imp = pd.Series(np.abs(contribs[:, :-1]).mean(0), index=X_test.columns)
        # print("mean |SHAP|", shap_imp.sort_values(ascending=False).head(20), sep="\n\n")

        # shap_grp = shap_imp.groupby(group_of).sum()
        # print((shap_grp / shap_grp.sum()).sort_values(ascending=False))
    
    if model == 'RF':
        RF_imp = results_dict["feature_importances"]
        top = RF_imp.nlargest(25)
        plt.barh(top.index.astype(str), top.values)
        plt.xlabel("feature importance")
        plt.title(f"{model}: Feature Importance")
        plt.tight_layout()
        plt.show()
        plt.savefig(f'{model}/figures/{model}_feature_importance{suffix}.png')
        plt.close()

# ====================================
### MAKE PLOTS PER SELECTED CATEGORIES
# ====================================
# bias preds
# from https://github.com/ACCORD-NWP/AccordDaTools/blob/develop/scripts/plotvarbccoeff.py (with added colors)
pred_map = {1 : '1 (constant)         ',
            2 : '1000-300hPa thickness',
            3 : '200-50hPa thickness  ',
            4 : 'T_skin               ',
            5 : 'total column water   ',
            6 : '10-2hPa thickness    ',
            7 : '50-5hPa thickness    ',
            8 : 'surface wind speed   ',
            9 : 'nadir view angle  ',
            10 : 'nadir view angle **2 ',
            11 : 'nadir view angle **3 ',
            12 : 'nadir view angle **4 ',
            13 : 'cos solar zen angle  ',
            14 : 'solar elevation      ',
            15 : 'TMI diurnal bias     ',
            16 : 'land or sea ice mask ',
            17 : 'view angle (land)    ',
            18 : 'view angle **2 (land)',
            19 : 'view angle **3 (land)',
            20 : 'ln(rain rate+1)   (1)',
            21 : 'ln(rain rate+1)**2(1)',
            22 : 'ln(rain rate+1)**3(1)',
            23 : 'ln(rain rate+1)   (2)',
            24 : 'ln(rain rate+1)**2(2)',
            25 : 'ln(rain rate+1)**3(2)',
            26 : 'ascent rate  (hPa/s) ',
            27 : 'descent rate (hPa/s) ',
            28 : 'land mask times winds',
            29 : 'day/night            ',
            30 : 'thermal contrast     ',
            31 : 'Radiosonde T 100-850 ',
            32 : 'Radiosonde T  30-200 ',
            33 : 'Radiosonde T   0- 60 ',
            34 : 'Radiosonde T s.elv**1',
            35 : 'Radiosonde T s.elv**2',
            36 : 'Radiosonde log press ',
            37 : 'cos solar zen (full) ',
        }

pred_cols = {  1 : 'black',
            2 : 'red',
            3 : 'orange',
            4 : 'black',
            5 : 'red',
            6 : 'black',
            7 : 'black',
            8 : 'green',
            9 : 'purple',
            10 : 'magenta',
            11 : 'blue',
            12 : 'black',
            13 : 'black',
            14 : 'black',
            15 : 'cyan',
            16 : 'darkcyan',
            17 : 'yellow',
            18 : 'yellowgreen',
            19 : 'darkolivegreen',
            20 : 'black',
            21 : 'black',
            22 : 'black',
            23 : 'black',
            24 : 'black',
            25 : 'black',
            26 : 'black',
            27 : 'black',
            28 : 'black',
            29 : 'black',
            30 : 'black',
            31 : 'black',
            32 : 'black',
            33 : 'black',
            34 : 'black',
            35 : 'black',
            36 : 'black',
            37 : 'black',
        }

# pred_id_X  -->  pred_map key  (X + 1)
onehot_cols = [c for c in X_test.columns if c.startswith('pred_id_')]
pred_to_descr = {c: int(c.rsplit('_', 1)[1]) + 1 for c in onehot_cols}
row_pred = X_test[onehot_cols].idxmax(axis=1).map(pred_to_descr).to_numpy()

if show_biaspred_plot:

    y_t = np.asarray(y_test).ravel()
    y_p = np.asarray(y_pred).ravel()
    lims = [min(y_t.min(), y_p.min()), max(y_t.max(), y_p.max())]

    plt.figure(figsize=(6, 6))
    for pid in sorted(set(row_pred)):
        m = row_pred == pid
        plt.scatter(y_t[m], y_p[m], s=6, alpha=0.6, c=pred_cols[pid])
    plt.plot(lims, lims, '--', color='grey', zorder=5)
    legend_handles = [Line2D([0], [0], marker='o', linestyle='', markersize=6, color=pred_cols[pid], label=f'{pred_map[pid].strip()}') for pid in sorted(set(row_pred))]
    plt.legend(handles=legend_handles, loc='lower right',title='VarBC predictors', fontsize=8, markerscale=1.2)
    plt.xlabel('True Betas', fontsize=15)
    plt.ylabel('Predicted Betas', fontsize=15)
    plt.xticks(fontsize=13)
    plt.yticks(fontsize=13)
    plt.xlim(lims); plt.ylim(lims)
    plt.gca().set_aspect('equal')
    plt.grid()
    plt.tight_layout()    
    plt.title(f"{model} (R2={r2:.3f}, MSE={mse:.3f})", fontsize=12)
    plt.savefig(f'{model}/figures/{model}_preds_ytest_VS_ypred{suffix}.png', dpi=150)
    plt.show()     

# per sensor:
if show_per_sensor_plot:
    sensor_cols = [c for c in X_test.columns if c.startswith('sensor_')]
    sensor_labels = {
        'sensor_3':  'AMSU-A',
        'sensor_15': 'MHS',
        'sensor_19': 'ATMS',
        'sensor_73': 'MWHS-2',
    }
    row_sensor = X_test[sensor_cols].idxmax(axis=1).to_numpy()

    present = [s for s in sensor_cols if (row_sensor == s).sum() > 0]
    ncols = 2
    nrows = int(np.ceil(len(present) / ncols))
    y_t = np.asarray(y_test).ravel()
    y_p = np.asarray(y_pred).ravel()
    lims = [min(y_t.min(), y_p.min()), max(y_t.max(), y_p.max())]

    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 6 * nrows), squeeze=False)
    axes = axes.ravel()

    for ax, sens in zip(axes, present):
        ms = row_sensor == sens
        for pid in sorted(set(row_pred[ms])):
            m = ms & (row_pred == pid)
            ax.scatter(y_t[m], y_p[m], s=6, alpha=0.6, c=pred_cols[pid])
        ax.plot(lims, lims, '--', color='black')
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_xlabel('True Betas', fontsize=13)
        ax.set_ylabel('Predicted Betas', fontsize=13)

        n = ms.sum()
        r2_s = r2_score(y_t[ms], y_p[ms])
        mse_s = mean_squared_error(y_t[ms], y_p[ms])
        ax.set_title(f"{sensor_labels.get(sens, sens)} (R2={r2_s:.3f}, MSE={mse_s:.3f})", fontsize=12)

    for ax in axes[len(present):]:
        ax.set_visible(False)
    # one shared legend covering every predictor in the test set
    legend_handles = [Line2D([0], [0], marker='o', linestyle='', markersize=6, color=pred_cols[pid], label=pred_map[pid].strip()) for pid in sorted(set(row_pred))]
    fig.legend(handles=legend_handles, loc='lower right', title='VarBC predictors', fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 1])
    fig.savefig(f'{model}/figures/{model}_per_sensor_ytest_VS_ypred{suffix}.png', dpi=150)
    plt.show()
    plt.close(fig)

# Sensors:
if show_sensor_plot:
    colors = []
    for idx, row in X_test.iterrows():
        if row['sensor_3'] == 1:
            colors.append('purple')
        elif row['sensor_15'] == 1:
            colors.append('darkturquoise')
        elif row['sensor_73'] == 1:
            colors.append('orange')
        else:
            colors.append('black')
    
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, y_pred, c=colors, s=6, alpha=0.6, rasterized=True, linewidths=0)
    plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], '--', color='red')
    plt.xlabel('True Betas')
    plt.ylabel('Predicted Betas')
    unique_colors = ["purple", "darkturquoise", "orange"]
    sensor_labels = {
        0: 'AMSU-A',
        1: 'MHS',
        2: 'MWHS2'
    }
    legend_handles = [Patch(facecolor=c, label=sensor_labels[i]) for i, c in enumerate(unique_colors)]
    #plt.legend(handles=legend_handles, loc='lower right', title='Sensors')
    plt.title(f"{model} (R2={r2:.3f}, MSE={mse:.3f})", fontsize=12)
    plt.xlabel('True Betas', fontsize=15)
    plt.ylabel('Predicted Betas', fontsize=15)
    plt.xticks(fontsize=13)
    plt.yticks(fontsize=13)
    plt.tight_layout()
    plt.grid(True)
    plt.savefig(f'{model}/figures/{model}_sensors_ytest_VS_ypred{suffix}.png')
    plt.show()  

# Satellites:
if show_sat_plot:
    colors = []

    for idx, row in X_test.iterrows():
        if row['sat_3'] == 1:
            colors.append('purple')
        elif row['sat_5'] == 1:
            colors.append('blue')
        elif row['sat_209'] == 1:
            colors.append('green')
        elif row['sat_223'] == 1:
            colors.append('orange')
        elif row['sat_523'] == 1:
            colors.append('red')
        else:
            colors.append('black')

    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, y_pred, alpha=0.5, c=colors)
    plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], '--', color='red')
    plt.xlabel('True Betas')
    plt.ylabel('Predicted Betas')
    unique_colors = ["purple", "darkturquoise", "orange"]
    sensor_labels = {
        0: 'AMSU-A',
        1: 'MHS',
        2: 'MWHS2'
    }
    legend_handles = [Patch(facecolor=c, label=sensor_labels[i]) for i, c in enumerate(unique_colors)]
    #plt.legend(handles=legend_handles, loc='lower right', title='Sensors')
    #plt.title(f"{model} removing {sensor} from training (MSE: {round(mse, 4)})")
    plt.xlabel('True Betas', fontsize=15)
    plt.ylabel('Predicted Betas', fontsize=15)
    plt.xticks(fontsize=13)
    plt.yticks(fontsize=13)
    plt.tight_layout()
    plt.grid(True)
    plt.savefig(f'{model}/figures/{model}_sats_ytest_VS_ypred{suffix}.png')
    plt.show()  


