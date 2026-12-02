# A ML based approach for bias correction of microwave radiances in Regional NWP

## Collaborators: 

Alice Abramowicz, Isabel Monteiro, Kirien Whan, Irene Garcia Marti & Sanne Willems.

## Project description:

HARMONIE-AROME is a regional Numerical Weather Prediction (NWP) model used for short-range weather forecasting in several operational centers across Europe. 
NWP models rely on data assimilation (DA) which aims to define the most accurate conditions of the current state of the atmosphere. 

Microwave radiance observations are crucial in DA but they are subject to systematic biases that need to be considered in the assimilation process. 
Currently, in HARMONIE-AROME, bias correction of microwave radiance observations is performed with VarBC which consists of linear models which are updated at each cycle in an adaptive approach. 
Although this approach is effective in a global NWP model, it comes with challenges for regional NWP.

This research explores an alternative way to correct for the biases of microwave radiances before they enter the DA process using machine learning (ML) techniques, such as neural networks (NN), adaptive boosting (AB), extreme gradient boosting (XGB) and random forests (RF). 
These ML bias predictions, found offline, are then integrated into HARMONIE-AROME and used in the DA, referred to as ML-DA approach. 
Subsequently, the forecasts arising from the ML-DA approach are compared with the  forecasts arising from the traditional DA system in HARMONIE-AROME. 

## Table of Contents:
1. Data preparation
   1. Pipeline:
          1. ODB preparation
          2. VarBC preparation
          3. Create full datasets
   2. Create train/val/test sets
2. Datasets
3. Data exploration
4. ML models fitting
   1. Training and evaluating the ML models
   2. Sensitivity analysis
5. Implementing ML bias correction in an NWP experiment (offline setting)

## Practical information: how to run the project

To execute the full data-engineering workflow, you will need access to your observational files:

- odb_ccma files
- VarBC.cycle files

## Data Preparation
For this project, we need to create a training and a testing dataset. 
To ensure generalizability, we use different geographical domains for training and testing: the 
- Training: the DINI domain
- testing: the Dutch domain.

<img width="549" height="547" alt="DINI_Dutch_Domains" src="https://github.com/user-attachments/assets/d01d25ef-ef4f-4ed6-9d1a-9e47ae7e137d" />

Configuration files are provided for both datasets:

- `config/dini.yaml`: training
- `config/dutch.yaml`: tesing

Adjust these files as needed, then generate datasets using the command line: 

```python3 pipeline_dataset.py --config config/CONFIG_FILE.yaml```

The pipeline will take care of:


1. ODB preparation

    1. `untar_odb.sh`
    
        untar your odb_ccma files

    2. `WriteODBreq_sat.sh`

        From the odb_ccma files, make an SQL request to fetch, for each satellite-sensor-channel, variables of interest such as:
        - first-guess departures
        - analysis departures
        - observation values

        Store your resulting satellite ODB tables in csv files for each $yy$mm$dd$cy.

2. VarBC preparation

    1. `varbc_dataset_preparation.py`

        Gather the VarBC cycles into a unified dataframe and save it in csv.

3. Create full datasets

    1. `JoinLoopVarbc.py`

        Read the VarBC csv dataset and the CCMA files. 
        In the CCMA files, compute statistics from:
        - first-guess departures 
        - analysis departures
        - bias-corrected first guess
        - observation values
        Match the rows from VarBC and CCMA files based on their ['time', 'sat', 'sensor', 'channel'];
        Create `big_df_stats_{$EXP}.csv` and save them in **final_df**.

P.S. files and directories can be defined in both the config and `pipeline_dataset.py`.

Once you have run this pipeline for your different domains, you can create your final training/testing/validating sets with `create_X_train_test.py`

From `big_df_stats_{$EXP}.csv`:
- Choose strategy for the missing values (e.g., for the covariances of non-existent predictors if you want to keep them);
- Create one-hot vectors;
- Design new features;
- Scale variables;
- Create the final training, validating and testing sets.

## Datasets

Find example datasets for DINI and dutch domains in `datasets/`.

## Data exploration

Find scripts to plot params and sensor distributions under `pipeline_datasets/scripts/`.

## ML models

1. Perform a hyperparameter search for the ML models and evaluate the results.
2. Sensitivity analysis:

Evaluate the impact of different sensor in the training by removing some sensor from the training set and comparing the results with the models trained with all data.

## Implementing ML bias correction in an NWP experiment (offline setting)

Once the ML inference is performed, feed your new ML bias coefficient predictions back to the `VARBC.cycles` of your experiment with the script `update_VarBC.py`. You can now arrange the scripts of your NWP to read these ML-based VarBC.cycle files during the analysis. In H-A (cycles 43-46-49), you can do so with the script `Fetch_assim_data`.

Make sure that VarBC does not activate to update your ML bias predictions. This can be done by imposing a very high stiffness parameter $M^j$ in the adaptivity matrix $B_\beta$ in the variational cost fuction: 

<img width="1409" height="89" alt="Variational_J_bias" src="https://github.com/user-attachments/assets/d52ac78a-5600-41f9-a6ae-f1534e7dec14" />


In H-A (cy43-46-49), you can do so in your NWP experiment namelist `harmonie_namelists.pm` by setting NBG very high for the sensors of interest:
```
varbc=(
 NAMVARBC=>{
 },
 NAMVARBC_RAD=>{
    ...
    'NBG_$SENSOR' ==> ...
 }
 ```
