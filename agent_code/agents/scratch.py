import pandas as pd
import numpy as np
import pathlib
from langchain.tools import tool
import json
import numpy
from pydantic import BaseModel
from data_science_agent.agent_code.support_functions.formatting_functions import format_document_list, return_descriptive_stats
from langchain.messages import SystemMessage, HumanMessage, ToolMessage

interp_points = pd.Index(np.linspace(11, 50, 25), name="depth")


dataset_filepath = "/Users/Work/Desktop/OceanX/Agents/data_science_agent/raw_data/Regions/Alaska/dataset_1/raw_data/954156_v1_ctd.csv"
test_df = pd.read_csv(dataset_filepath)[["depth", "temperature"]].sort_values("depth", ascending=True)
test_df = test_df[test_df["depth"] <= 50]
test_df = test_df[test_df["depth"] >= 10]
test_df = test_df.drop_duplicates(["depth"]).reset_index(drop=True)

# Lets try calculating d_temperature / d_depth
derivative_of = test_df["temperature"]
print(derivative_of)
print("")
print("")
print("")
derivative_of = derivative_of.rolling(window=3, min_periods=1).mean()
print(derivative_of)
with_respect_to = test_df["depth"].to_numpy()

derivative = np.gradient(derivative_of, with_respect_to)
print(derivative)


print(test_df.head())

import tiktoken
enc = tiktoken.encoding_for_model("gpt-5.2")
assert enc.decode(enc.encode("hello world")) == "hello world"


raise

print(len(test_df))
test_df = test_df.set_index(["depth"])
print(test_df)
print("")
print("")
test_df = test_df.reindex(test_df.index.union(interp_points))
print(test_df)
print("")
print("")
test_df_interpolated = test_df.interpolate(axis='index')
print(test_df_interpolated)
print("")
print("")
test_df_sampled_grid = test_df_interpolated.loc[interp_points]
print(test_df_sampled_grid)
print("")
print("")
test_df_sampled_grid = test_df_sampled_grid.reset_index(drop=False)
print(test_df_sampled_grid)



raise


class AverageCollectRequest(BaseModel):
    dataset_id: str
    selected_binning_column: str
    selected_categorical_columns: list[str]

class AverageCollectRequests(BaseModel):
    requests: list[AverageCollectRequest]


def binned_average_collects(requests: AverageCollectRequests, active_datasetz):
    """
    If a dataset contains multiple collects, it is sometimes necessary to average these multiple collects
    into a single dataframe. For example, when asked about the general characters of a region. Given an
    AverageCollectRequests Pydantic Model this tool:

        - Loops through each AverageCollectRequest Pydantic model in the AverageCollectRequests model

            - For each request:
                - Selects the requested dataset from the active dataset registry using dataset_id
                - Splits the request dataset into groups based on the selected_categorical_columns you specify
                - Automatically identify optimal binning bounds and bin width based on the selected_binning_column you specify
                - Bins all observations in each dataset group and averages them
                - Averages all dataset groups
                - Updates the active datasets registry with the binned_average_collect

        - Returns an ActiveDatasetsInfo Pydantic Model containing ActiveDatasetInfo Pydantic models

    IMPORTANT: selected_binning_column must be a numerical, non-categorical column. For example:

    Args:
        -
    """

    average_requests = requests.requests
    active_dataset_infos = []
    for request in average_requests:
        dataset_id = request.dataset_id
        selected_categorical_columns = request.selected_categorical_columns
        selected_binning_column = request.selected_binning_column

        # Select dataset from id
        selected_dataset = active_datasetz[dataset_id]["dataset_df"]

        # Split dataset into groups based on selected_categorical_columns
        grouped_datasets = selected_dataset.copy().groupby(selected_categorical_columns)

        # Identify the optimal binning bounds and bin width
        group_mins = []
        group_maxs = []
        average_diffs = []
        grouped_datasets = list(grouped_datasets)

        for _, grouped_dataset in grouped_datasets:
            grouped_dataset = grouped_dataset.reset_index()
            grouped_dataset = grouped_dataset.sort_values(by=selected_binning_column, ascending=True)
            binning_column = grouped_dataset[selected_binning_column]
            diffs = binning_column.diff().mean()
            binning_min = binning_column.min()
            binning_max = binning_column.max()
            group_mins.append(binning_min)
            group_maxs.append(binning_max)
            average_diffs.append(diffs)

        min_bound = np.floor(max(group_mins) + 1)  # Round up
        max_bound = np.floor(min(group_maxs))  # Round down
        bin_width = max((0.25, np.round(np.mean(average_diffs))))
        num_bin_edges = int(np.floor((max_bound - min_bound) / bin_width)+1)
        bin_edges = np.linspace(start=min_bound, stop=max_bound, num=num_bin_edges)

        averaged_grouped_datasets = []
        for _, grouped_dataset in grouped_datasets:
            # Bin each group and assign bin column to grouped dataframe
            binning_column = grouped_dataset[selected_binning_column]
            bin_assignments = pd.cut(x=binning_column, bins=bin_edges, labels=False, include_lowest=True)
            grouped_dataset["bin_assignment"] = bin_assignments

            # Drop all rows where bin_assignment is nan
            grouped_dataset = grouped_dataset[grouped_dataset["bin_assignment"].notna()]

            # Group by bin_assignment,calculate the mean, and reorder again for good measure
            averaged_grouped_dataset = grouped_dataset.groupby(["bin_assignment"]).mean(numeric_only=True)
            averaged_grouped_dataset = averaged_grouped_dataset.sort_values(by=selected_binning_column, ascending=True)
            averaged_grouped_datasets.append(averaged_grouped_dataset)


        # Average each averaged dataset to return the overall collect average
        concatenated_dataset = pd.concat(averaged_grouped_datasets)
        average_collect = concatenated_dataset.groupby(concatenated_dataset.index).mean(numeric_only=True)
        average_collect.reset_index(drop=True, inplace=True)

        return average_collect



dataset_id = "1"
active_datasets = {dataset_id: {"dataset_df": test_df}}
selected_categorical_columns = ["CAST", "LATITUDE", "LONGITUDE"]

average_collect_request = AverageCollectRequest(dataset_id=dataset_id,
                                                selected_binning_column="DEPTH",
                                                selected_categorical_columns=selected_categorical_columns)
average_collect_requests = AverageCollectRequests(requests=[average_collect_request])



return_averaged_df = binned_average_collects(requests=average_collect_requests, active_datasetz=active_datasets)
print(len(return_averaged_df))
print(return_averaged_df.head())


"""
grouped_dfs = test_df.groupby(["CAST", "LATITUDE", "LONGITUDE"])

for key, group_df in grouped_dfs:
    print(key)
    print(group_df.head())
    print(len(group_df))




group_mins = []
group_maxs = []
average_diffs = []
for key, binned_dataset in grouped_dfs:
    binned_dataset = binned_dataset.sort_values(by=selected_binning_column, ascending=True)
    binning_column = binned_dataset[selected_binning_column]
    diffs = binning_column.diff().mean()
    binning_min = binning_column.min()
    binning_max = binning_column.max()
    group_mins.append(binning_min)
    group_maxs.append(binning_max)
    average_diffs.append(diffs)

min_bound = np.floor(max(group_mins)+1) # Round up
max_bound = np.floor(min(group_maxs)) # Round down
bin_width = max((0.25, np.round(np.mean(average_diffs))))
print(min_bound)
print(max_bound)
print(bin_width)


# Calculate the bin number from the step size
num_bins = int(np.floor(max_bound-min_bound/bin_width)+1)
           int(np.floor(max_bound-min_bound/bin_width)+1)
print(num_bins)



grouped_df_list = list(grouped_dfs)
test_df = grouped_df_list[0][1]
test_df = test_df.sort_values(by=selected_binning_column, ascending=True).reset_index(drop=True)
print("HEAD PRINT HERE")
print(test_df.head())
print("END HEAD PRINT HERE")
num_edges = int(np.floor((max_bound - min_bound) / bin_width)) + 1
bin_edges = np.linspace(min_bound, max_bound, num=num_edges)

print("")
print("")
print("")
print("")
binned_column = pd.cut(test_df[selected_binning_column], bin_edges, labels=False)
print(type(binned_column))

print(len(bin_edges))
for index in range(5000, 5500):
    print(binned_column[index])

SELECTED_COLUMN = test_df[selected_binning_column]
print(type(SELECTED_COLUMN))
print(len(SELECTED_COLUMN))
print(SELECTED_COLUMN[140333])

print("")
print("")
print("")
# Ok so now the index of the series returned from pd.cut corresponding to the series from test_df[selected_binning_column]
# which corresponds to the index of the overall grouped dataset (test_df)

# Contruct a new dataframe from the columns of test_df
averaged_df = pd.DataFrame(columns=test_df.columns)
print(averaged_df.head())

# will this work

# Strip out all the non-numerical columns from the grouped dataset
test_df_numerical = test_df.select_dtypes(include='number')
averaged_df = pd.DataFrame(columns=test_df_numerical.columns)

for row_index, bin_index in enumerate(binned_column):
    if np.isnan(bin_index):
        continue
    else:
        if bin_index in averaged_df.index:
            # Average here
            intermediate_df = pd.DataFrame([averaged_df.loc[bin_index], test_df_numerical.loc[row_index]])
            averaged_df.loc[bin_index] = intermediate_df.mean(axis=0, numeric_only=True)
        else:
            averaged_df.loc[bin_index] = test_df_numerical.loc[row_index]

print("")
print("")
print("")
print("")
print(len(bin_edges))
print(len(averaged_df))
print(averaged_df.head())
"""




