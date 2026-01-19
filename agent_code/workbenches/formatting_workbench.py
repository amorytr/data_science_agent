from data_science_agent.agent_code.support_functions.formatting_functions import return_descriptive_stats
from pydantic import BaseModel, model_validator
import copy
from typing import Literal
import ast
from langchain.tools import tool
from pandas.api.types import is_numeric_dtype
import json
import numpy as np
import uuid
import pandas as pd
from data_science_agent.agent_code.support_functions.pydantic_models import (DatasetIDsandColumns,
                                                                             DatasetInfo,
                                                                             ActiveDatasetsInfo,
                                                                             ReorderRequests,
                                                                             CategoricalValueRequests,
                                                                             FilterColumnRequests,
                                                                             CategoricalValueReturn,
                                                                             CategoricalValueReturns,
                                                                             CategoricalAssociationRequests,
                                                                             CategoricalAssociationReturn,
                                                                             CategoricalAssociationReturns,
                                                                             AverageCollectRequests,
                                                                             InterpolationRequests,
                                                                             ConcatenationRequest,
                                                                             FormattingSteps)



class FormattingWorkbench:
    def __init__(self, management_and_prep_workbench):
        self.active_datasets = management_and_prep_workbench.active_datasets
        self.latest_sub_agent_tool_call = management_and_prep_workbench.latest_sub_agent_tool_call
        self._previous_tool_calls = []


    def active_dataset_infos(self):
        active_dataset_infos = []

        for dataset_id in self.active_datasets:
            dataset_info = self.active_datasets[dataset_id]
            if "plot" in dataset_info:
                active_dataset_infos.append(DatasetInfo(dataset_id=dataset_id,
                                                        status=dataset_info["status"],
                                                        dataset_description=dataset_info["dataset_description"]))
            else:
                active_dataset_infos.append(DatasetInfo(dataset_id=dataset_id,
                                                        status=dataset_info["status"],
                                                        dataset_filepath=dataset_info["dataset_filepath"],
                                                        dataset_description=dataset_info["dataset_description"],
                                                        dataset_descriptive_stats=dataset_info["descriptive_stats"],
                                                        dataset_column_definitions=json.dumps(dataset_info["column_definitions"])))

        active_dataset_infos = ActiveDatasetsInfo(dataset_infos=active_dataset_infos)
        return active_dataset_infos

    def tool_factory(self):

        @tool
        def arrange_formatting_steps(steps_per_dataset: FormattingSteps) -> FormattingSteps or str:
            """
            REQUIRED use cases:
                - This MUST be the first tool you call.
                - This tool MUST be called as a single tool call on ALL datasets passed to you by the manager
                - This tool MUST be called again if your previous attempt returned an error
                - Used to structure recommended formatting steps as a neat string and ensure necessary prerequisites and inputs are met
            REQUIRED prerequisites:
                - None

            Args:
                -steps_per_dataset: A Pydantic model containing a list of:
                    - dataset_id: the id of the relevant dataset
                    - steps: a list of formatting steps associated with dataset_id
                        - Each step contains:
                            - step: the name of the tool to be called
                            - required_columns: the names of the dataset columns required for the tool call to execute
                            - required_inputs: the input arguments to the tool
                            - columns_remaining_after_step: the columns remaining after the tool is executed.
                    - ex: steps_per_dataset = [dataset_id=X, steps=[FormattingStep(step=N...),...]]]
                    - ex: steps_per_dataset = [[dataset_id=Y, steps=[FormattingStep(step=N...),...]],
                                               [dataset_id=Z, steps=[FormattingStep(step=N...),...]]]

            Returns:
                - Formatting steps per dataset as a json string
            """

            self.latest_sub_agent_tool_call.append("Formatting agent is validating its data preparation plan...")
            value_errors = []
            for dataset in steps_per_dataset.steps_per_dataset:
                dataset_id = dataset.dataset_id
                formatting_steps = dataset.steps
                remaining_columns = formatting_steps[0].columns_remaining_after_step
                previous_step = formatting_steps[0].step

                for step_index, step in enumerate(formatting_steps[1:]):
                    step_name = step.step

                    # Check column alignment condition
                    remaining_set = set(remaining_columns)
                    required_columns = step.required_columns
                    required_set = set(step.required_columns)

                    if required_set.issubset(remaining_set):

                        # Check input alignment condition for average_all_dataset_collects
                        if step_name == "average_all_dataset_collects":
                            step_required_inputs = step.required_inputs
                            full_inputs = []
                            for required_input in step_required_inputs:
                                full_inputs.extend(required_input.input_values)

                            full_inputs_set = set(full_inputs)
                            if not full_inputs_set.issubset(remaining_set):
                                error_string = (
                                    f" In dataset {dataset_id}, step: {step_name} specifies the input values as {full_inputs} "
                                    f"however, the columns remaining after the previous step: {previous_step} were {remaining_columns}. "
                                    f"The likely cause is the tool select_columns was used to select only {remaining_columns} when {required_columns} and {full_inputs} are necessary. "
                                    f"Please revise plan and recall arrange_formatting_steps")
                                value_errors.append(error_string)

                    else:
                        error_string = (
                            f" In dataset {dataset_id}, step: {step_name} requires {required_columns} however, the columns remaining after "
                            f"the previous step: {previous_step} were {remaining_columns}. "
                            f"The likely cause is the tool select_columns was used to select only {remaining_columns} when {required_columns} are necessary. "
                            f"Please revise plan and recall arrange_formatting_steps")
                        value_errors.append(error_string)

                    remaining_columns = step.columns_remaining_after_step
                    previous_step = step_name

            if value_errors:
                self.latest_sub_agent_tool_call.append("Looks like there was an error validating the data preparation plan...")
                error_observation = "\n".join(value_errors)
                return error_observation
            else:
                print(steps_per_dataset.model_dump_json(indent=2))
                return steps_per_dataset


        @tool
        def select_columns(subset_specifications: DatasetIDsandColumns) -> ActiveDatasetsInfo:
            """
            REQUIRED use cases:
		        - The user's query asks about a specific feature or pair of features in the dataset
			        - For example: Retrieve A, B, and C data from dataset X
	        REQUIRED prerequisites:
		        - arrange_formatting_steps

            Args:
                - subset_definitions: A Pydantic model consisting of a list of Pydantic SubsetSpecification models.
                - Each SubsetSpecification contains:
                    - dataset_id: The id of the full dataset represented as a string
                    - selected_column_names: The names of the columns to be selected from the dataset corresponding to dataset_id
                    - subset_description: A description of the subset dataset in the context of the full dataset it was derived from

            Returns:
                - A new dataset containing ONLY the selected columns, DELETING the old dataset for each provided SubsetSpecification.
            """

            # Extract parameters
            subset_infos = []
            subset_specs = subset_specifications.subset_specifications
            for spec in subset_specs:
                dataset_id = spec.dataset_id
                selected_column_names = spec.selected_column_names
                subset_description = spec.subset_description
                selected_column_str = ", ".join(selected_column_names)
                tool_desc_string = f"Formatting agent is creating a subset with columns {selected_column_str} from dataset {dataset_id}"
                self.latest_sub_agent_tool_call.append(tool_desc_string)

                # Construct the subset
                selected_dataset = self.active_datasets[dataset_id]["dataset_df"]

                column_definitions = self.active_datasets[dataset_id]["column_definitions"]
                selected_column_definitions = {column_name: column_definitions[column_name] for column_name in
                                               selected_column_names}
                subset_df = selected_dataset[selected_column_names].reset_index(drop=True)

                # Calculate the descriptive statistics
                subset_descriptive_stats = return_descriptive_stats(subset_df)

                # Construct the status string
                status_string = f"Successfully construct subset {dataset_id} and saved to workbench."

                # Save to self.active_datasets, overwriting existing dataset_id values
                self.active_datasets[dataset_id] = {"dataset_id": dataset_id,
                                                    "status": status_string,
                                                    "dataset_description": subset_description,
                                                    "dataset_filepath": self.active_datasets[dataset_id]["dataset_filepath"],
                                                    "dataset_df": subset_df,
                                                    "descriptive_stats": subset_descriptive_stats,
                                                    "column_definitions": selected_column_definitions}

                subset_infos.append(DatasetInfo(dataset_id=dataset_id,
                                                status=status_string,
                                                dataset_filepath=self.active_datasets[dataset_id]["dataset_filepath"],
                                                dataset_description=subset_description,
                                                dataset_descriptive_stats=subset_descriptive_stats,
                                                dataset_column_definitions=json.dumps(selected_column_definitions)))

            self._previous_tool_calls.append("select_columns")
            active_datasets_info = ActiveDatasetsInfo(dataset_infos=subset_infos)
            return active_datasets_info

        @tool
        def monotonic_increasing_sort(requests: ReorderRequests) -> ActiveDatasetsInfo:
            """
            REQUIRED use cases:
		        - The user's query specifies or implies an analysis where a monotonic order is necessary
		            - For example: when constructing the profile of a feature versus depth.
		        - The user's query requires formatting steps which have monotonic ordering as a prerequisite
			        - For example: prior to interpolation

	        REQUIRED prerequisites:
		        - arrange_formatting_steps

            Args:
                - ReorderRequests: a Pydantic model containing a list of Pydantic ReorderRequest models
                - Each ReorderRequest model contains:
                    - dataset_id: the id of the dataset to be reordered
                    - reorder_column_name: the name of the column the dataset should be reordered on

            Returns:
                - A new dataset containing the selected columns, overwriting the old dataset for each provided ReorderRequest
            """

            reorder_requests = requests.reorder_requests
            request_returns = []
            for reorder_request in reorder_requests:
                dataset_id = reorder_request.dataset_id
                reorder_column_name = reorder_request.reorder_column_name
                tool_desc_string = f"Formatting agent is ordering dataset {dataset_id} based on column {reorder_column_name}"
                self.latest_sub_agent_tool_call.append(tool_desc_string)

                selected_dataset = self.active_datasets[dataset_id]["dataset_df"]
                selected_dataset = selected_dataset.sort_values(by=reorder_column_name, ascending=True)

                # Compute descriptive stats
                selected_dataset_descriptive_stats = return_descriptive_stats(selected_dataset)
                
                # Update self.active_datasets
                self.active_datasets[dataset_id]["dataset_df"] = selected_dataset.reset_index(drop=True)
                self.active_datasets[dataset_id]["descriptive_stats"] = selected_dataset_descriptive_stats 
                
                # Construct the status string
                status_string = f"Successfully reordered dataset such that column {reorder_column_name} is monotonically increasing"
                # Construct the return Pydantic struct
                request_returns.append(DatasetInfo(dataset_id=dataset_id, 
                                                   status=status_string,
                                                   dataset_filepath=self.active_datasets[dataset_id]["dataset_filepath"],
                                                   dataset_description=self.active_datasets[dataset_id]["dataset_description"],
                                                   dataset_descriptive_stats=selected_dataset_descriptive_stats,
                                                   dataset_column_definitions=json.dumps(self.active_datasets[dataset_id]["column_definitions"])))

            self._previous_tool_calls.append("monotonic_increasing_sort")
            reorder_return = ActiveDatasetsInfo(dataset_infos=request_returns)
            return reorder_return

        @tool
        def return_categorical_associations(requests: CategoricalAssociationRequests) -> CategoricalAssociationReturns:
            """
            REQUIRED use cases:
		        - If the user's request requires you to identify specific collects within the dataset
			        - For example: If the user asks you for the descriptive statistics of a single collect
			        - For example: If the user asks you to average N collects meeting X criteria
	        REQUIRED prerequisites:
		        - arrange_formatting_steps

            Args:
                - requests: A CategoricalAssociationRequests Pydantic model containing a list of CategoricalAssociationRequest models
                    - Each CategoricalAssociationRequest model contains:
                        - dataset_id: the id of the dataset
                        - selected_column_names: the names of the columns whose unique combinations (associations) should be retrieved.
                            - IMPORTANT: All selected_column_names must correspond to categorical columns ONLY

            Returns: A pydantic model containing a csv of categorical value associations for each provided CategoricalAssociationRequest
            """
            association_requests = requests.requests
            associations = []
            for association_request in association_requests:
                dataset_id = association_request.dataset_id
                selected_dataset = self.active_datasets[dataset_id]["dataset_df"]
                selected_column_names = association_request.selected_column_names

                selected_column_names_str = ", ".join(selected_column_names)
                tool_desc_string = (
                    f"Formatting agent is looking up categorical associates for columns {selected_column_names_str}"
                    f" in dataset {dataset_id}.")
                self.latest_sub_agent_tool_call.append(tool_desc_string)

                # Create a subset
                subset_df = selected_dataset[selected_column_names].copy()
                grouped_subset_df = subset_df.drop_duplicates(selected_column_names)

                # Convert to csv
                group_subset_df_csv = grouped_subset_df.to_csv(index=False)

                associations.append(CategoricalAssociationReturn(dataset_id=dataset_id,
                                                                 categorical_associations=group_subset_df_csv))

            self._previous_tool_calls.append("return_categorical_associations")
            categorical_associations_returns = CategoricalAssociationReturns(associations=associations)
            return categorical_associations_returns

        @tool
        def average_all_dataset_collects(requests: AverageCollectRequests) -> ActiveDatasetsInfo:
            """
            REQUIRED use cases:
		        - If the user's request asks a GENERAL question about a dataset with multiple collects
			        - For example: If the user asks "How did A vary with B and C during the X expedition" if X has multiple collects
		        - If the user's request refers to a GENERAL aspect dataset with multiple collects but does not specify a subset
			        - For example: If the user asks "Overall, what was the typical Y vs Z profile in the X dataset?"
		        - If the user's request asks a GENERAL question about a subset of collects within a dataset with multiple collects
			        - For example: If the user asks "What is the correlation between D and F in the top N collects from expedition A?"
		        - If the user's request contains the word "average"
	        REQUIRED prerequisites:
		        - arrange_formatting_steps
		        - a dataset containing at least one categorical column to group collects on.

            Args:
                - requests: An AverageCollectRequests Pydantic model containing a list of AverageCollectRequest models
                    - Each AverageCollectRequest model contains:
                        - dataset_id: the id of the dataset
                        - selected_categorical_columns: the categorical columns used to split the dataset into collect groups
                        - selected_binning_column: the name of the non-categorical numeric column used to standardize all collects
                        in the dataset to a common number of observations. This should be one of the primary analytical
                        columns specified or implied by the user query.

            Returns:
                - A new averaged dataset made only of numerical columns, calculated from all specified collects for each AverageCollectRequest
            """

            average_requests = requests.requests
            active_dataset_infos = []
            for request in average_requests:
                dataset_id = request.dataset_id
                selected_categorical_columns = request.selected_categorical_columns
                selected_binning_column = request.selected_binning_column

                # Select dataset from id
                selected_dataset = self.active_datasets[dataset_id]["dataset_df"]

                # Split dataset into groups based on selected_categorical_columns
                grouped_datasets = selected_dataset.copy().groupby(selected_categorical_columns)

                selected_column_names_str = ", ".join(selected_categorical_columns)
                tool_desc_string = f"Formatting agent is averaging collects defined by {selected_column_names_str} from dataset {dataset_id}"
                self.latest_sub_agent_tool_call.append(tool_desc_string)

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
                num_bin_edges = int(np.floor((max_bound - min_bound) / bin_width) + 1)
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
                    averaged_grouped_dataset = averaged_grouped_dataset.sort_values(by=selected_binning_column,
                                                                                    ascending=True)
                    averaged_grouped_datasets.append(averaged_grouped_dataset)

                # Average each averaged dataset to return the overall collect average
                concatenated_dataset = pd.concat(averaged_grouped_datasets)
                average_collect = concatenated_dataset.groupby(concatenated_dataset.index).mean(numeric_only=True)
                average_collect = average_collect.reset_index(drop=True)

                # Calculate the new descriptive statistics and column definitions
                average_collect_descriptive_stats = return_descriptive_stats(average_collect)
                column_definitions = self.active_datasets[dataset_id]["column_definitions"]
                average_collect_column_definitions = {column_name: column_definitions[column_name] for column_name in
                                                      average_collect.columns}

                # Update active datasets workbench
                status_str = f"Successfully averaged multiple collects across dataset {dataset_id} and saved to workbench."
                self.active_datasets[dataset_id]["status"] = status_str
                average_collect_description = (self.active_datasets[dataset_id]["dataset_description"] +
                                                                           "\n\n" + "The current form of the dataset is averaged "
                                                                                    "across multiple collects to provide general, "
                                                                                    "regional representation of the data.")
                self.active_datasets[dataset_id]["dataset_description"] = average_collect_description
                self.active_datasets[dataset_id]["dataset_df"] = average_collect
                self.active_datasets[dataset_id]["descriptive_stats"] = average_collect_descriptive_stats
                self.active_datasets[dataset_id]["column_definitions"] = average_collect_column_definitions


                # Append to active dataset infos
                active_dataset_infos.append(DatasetInfo(dataset_id=dataset_id,
                                                        status=status_str,
                                                        dataset_filepath=self.active_datasets[dataset_id]["dataset_filepath"],
                                                        dataset_description=average_collect_description,
                                                        dataset_descriptive_stats=average_collect_descriptive_stats,
                                                        dataset_column_definitions=json.dumps(average_collect_column_definitions)))


            self._previous_tool_calls.append("average_all_dataset_collects")
            active_dataset_infos = ActiveDatasetsInfo(dataset_infos=active_dataset_infos)

            return active_dataset_infos


        @tool
        def interpolate_dataset_or_datasets(requests: InterpolationRequests) -> ActiveDatasetsInfo or str:
            """
            REQUIRED use cases:
		        - If the user asks for an analysis that would benefit from a uniform distance between observations
			        - For example: "How does quickly X change with Y in dataset Z?"
			        - For example: "Calculate the derivative of X vs Y from dataset Z"
		        - If the user's request implies an analysis that would benefit from a uniform distance between observations
			        - For example: Certain oceanographic phenomena can be detected by taking the derivative of two features
		        - If the user's request requires or implies a row-to-row comparison between datasets with a different number of observations
			        - For example: "Is there a correlation between column A from dataset X and column B from dataset Y?" If X and Y have a different number of rows
            REQUIRED prerequisites:
                - If the dataset contains multiple collects:
		            - average_all_dataset_collects or filter_by_column_value to a single collect are required
		            - arrange_formatting_steps
		        - If the dataset contains a single collect:
		            - arrange_formatting_steps

            Args:
                requests: a list of InterpolationRequest Pydantic models
                    - each InterpolationRequest Pydantic contains:
                        - dataset_id: the id of the dataset to be selected
                        - interpolation_axis_column_name: the name of teh column to base the interpolation on
                        - interpolation_axis_start: the starting value to interpolate at
                        - interpolation_axis_end: the ending value to interpolate at
                        - interpolation_axis_increment: the interpolation increment between interpolation_axis_start and interpolation_axis_end
                        - jointly_interpolate: True if multiple datasets are provided in requests in preparation for some joint analysis (ensures all datasets are projected onto the same axis values)

            Returns:
                - A new, interpolated dataset containing only numeric columns and overwriting the old dataset for each InterpolationRequest
            """

            active_dataset_infos = []
            interpolation_requests = requests.requests

            # TODO:: Need to come up with a better way of doing this
            jointly_interpolate = False
            for request in interpolation_requests:
                if request.jointly_interpolate:
                    jointly_interpolate = True

            interpolation_requests = requests.requests
            # Note if jointly_interpolate is True we ignore the start, end, and increment parameters provided by the
            # model and instead calculate common interpolation bounds deterministically
            if jointly_interpolate:

                dataset_mins = []
                dataset_maxs = []
                dataset_counts = []
                for request in interpolation_requests:
                    dataset_id = request.dataset_id
                    request_dataset_descriptive_stats = json.loads(self.active_datasets[dataset_id]["descriptive_stats"])
                    dataset_mins.append(request_dataset_descriptive_stats[request.interpolation_axis_column_name]["min"])
                    dataset_maxs.append(request_dataset_descriptive_stats[request.interpolation_axis_column_name]["max"])
                    dataset_counts.append(request_dataset_descriptive_stats[request.interpolation_axis_column_name]["count"])

                # Calculate deterministic interpolation bounds
                min_bound = np.max(dataset_mins)
                max_bound = np.min(dataset_maxs)
                num_points = int(np.min(dataset_counts))  # Interpolate to the lowest resolution to maintain accuracy
                interpolation_points = np.linspace(np.ceil(min_bound), np.floor(max_bound), num_points)

            # Interpolation
            for request in interpolation_requests:

                dataset_id = request.dataset_id
                interpolation_axis_column_name = request.interpolation_axis_column_name

                tool_desc_string = f"Formatting agent is interpolating dataset {dataset_id} along the axis {interpolation_axis_column_name}"
                self.latest_sub_agent_tool_call.append(tool_desc_string)

                if not jointly_interpolate:
                    request_dataset_descriptive_stats = json.loads(self.active_datasets[dataset_id]["descriptive_stats"])

                    min_bound = float(request.interpolation_axis_start)
                    if min_bound < request_dataset_descriptive_stats[interpolation_axis_column_name]["min"]:
                        min_bound = float(request_dataset_descriptive_stats[interpolation_axis_column_name]["min"])

                    max_bound = float(request.interpolation_axis_end)
                    if max_bound > request_dataset_descriptive_stats[interpolation_axis_column_name]["max"]:
                        max_bound = float(request_dataset_descriptive_stats[interpolation_axis_column_name]["max"])

                    interpolation_axis_increment = int(request.interpolation_axis_increment)
                    num_points = int((max_bound - min_bound) / interpolation_axis_increment)
                    interpolation_points = np.linspace(np.ceil(min_bound), np.floor(max_bound), num_points)

                dataset = self.active_datasets[dataset_id]["dataset_df"]

                # For safety, check if there are duplicates in the interpolation_axis - if so, de-duplicate by averaging
                if dataset.duplicated(subset=[request.interpolation_axis_column_name]).any():
                    dataset = (
                        dataset.sort_values(request.interpolation_axis_column_name)
                        .groupby(request.interpolation_axis_column_name, as_index=False)
                        .mean(numeric_only=True)
                    )


                interpolation_axis_column_name = request.interpolation_axis_column_name
                interpolation_points = pd.Index(interpolation_points, name=interpolation_axis_column_name)

                # Set index to interpolation_Axis_column name
                dataset = dataset.set_index([interpolation_axis_column_name])

                # Insert NaNs at interpolation points
                interpolation_index = dataset.index.union(interpolation_points)
                dataset = dataset.reindex(interpolation_index)

                # Interpolate at interpolated points
                dataset = dataset.interpolate(axis="index")
                dataset = dataset.loc[interpolation_points]
                dataset = dataset.reset_index(drop=False)

                # Update the active_datasets workbench
                descriptive_stats = return_descriptive_stats(dataset)
                status_string = self.active_datasets[dataset_id]["status"] + "\n\n" + "Interpolated to a common set of points prior to analysis"
                interpolation_description = (self.active_datasets[dataset_id]["dataset_description"] + "\n\n" +
                                             f"The dataset has now been interpolated to a common set of values along the "
                                             f"{interpolation_axis_column_name} axis")
                column_definitions = self.active_datasets[dataset_id]["column_definitions"]
                column_definitions = {column_name: column_definitions[column_name] for column_name in dataset.columns}

                self.active_datasets[dataset_id]["status"] = status_string
                self.active_datasets[dataset_id]["dataset_df"] = dataset
                self.active_datasets[dataset_id]["descriptive_stats"] = descriptive_stats
                self.active_datasets[dataset_id]["column_definitions"] = column_definitions

                # Construct the dataset info return objects
                active_dataset_infos.append(DatasetInfo(dataset_id=dataset_id,
                                                        status=status_string,
                                                        dataset_filepath=self.active_datasets[dataset_id]["dataset_filepath"],
                                                        dataset_description=interpolation_description,
                                                        dataset_descriptive_stats=descriptive_stats,
                                                        dataset_column_definitions=json.dumps(column_definitions)))

            self._previous_tool_calls.append("interpolate_dataset_collects")
            active_dataset_infos = ActiveDatasetsInfo(dataset_infos=active_dataset_infos)
            return active_dataset_infos

        @tool
        def concatenate_datasets_and_relabel_columns(request: ConcatenationRequest) -> ActiveDatasetsInfo:
            """
            REQUIRED use cases:
		        - If the user's request specifies or implies the calculation of a derivative between two distinct datasets
		        - If the user's request asks for datasets to be concatenated
		        - If there is some analytical benefit to concatenating the datasets
	        REQUIRED prerequisites
		        - arrange_formatting_steps

            Args:
                request: ConcatenationRequest Pydantic object containing two ConcatenationDatasetInfo Pydantic objects
                    - Each ConcatenationDatasetInfo corresponds to one of the datasets being concatenated and contains:
                        - dataset_id
                        - dataset_original_column_names: a list of the original column names
                        - dataset_new_column_names: a list of the new column names ordered such that
                                                    dataset_new_column_names[0] corresponds to dataset_original_column_names[1], etc
                concat_axis: columns = put datasets next to one another left to right, index = put datasets on top of each other

            Returns:
                - A single concatenated dataset overwriting the datasets specified in the two ConcatenationDatasetInfo objects provided
            """

            #TODO:: function assumes the model will line up the old name lists and new name lists exactly if it doesn't do this its gonna cause big confusing problems down the road
            dataset_one_concat_info = request.dataset_one_info
            dataset_one_id = dataset_one_concat_info.dataset_id
            dataset_one_original_column_names = dataset_one_concat_info.dataset_original_column_names
            dataset_one_new_column_names = dataset_one_concat_info.dataset_new_column_names
            dataset_one_renaming_dict = {}
            for index, column_name in enumerate(dataset_one_original_column_names):
                dataset_one_renaming_dict[column_name] = dataset_one_new_column_names[index]

            dataset_two_concat_info = request.dataset_two_info
            dataset_two_id = dataset_two_concat_info.dataset_id
            dataset_two_original_column_names = dataset_two_concat_info.dataset_original_column_names
            dataset_two_new_column_names = dataset_two_concat_info.dataset_new_column_names
            dataset_two_renaming_dict = {}
            for index, column_name in enumerate(dataset_two_original_column_names):
                dataset_two_renaming_dict[column_name] = dataset_two_new_column_names[index]

            concat_axis = request.concat_axis

            # Rename columns
            dataset_one = self.active_datasets[dataset_one_id]["dataset_df"]
            dataset_one = dataset_one.rename(columns=dataset_one_renaming_dict)
            dataset_two = self.active_datasets[dataset_two_id]["dataset_df"]
            dataset_two = dataset_two.rename(columns=dataset_two_renaming_dict)

            # Concatenate
            concatenated_dataset = pd.concat([dataset_one, dataset_two], axis=concat_axis)
            descriptive_stats = return_descriptive_stats(concatenated_dataset)

            # Create column definitions
            column_definitions = {}
            dataset_one_column_definitions = self.active_datasets[dataset_one_id]["column_definitions"]
            dataset_two_column_definitions = self.active_datasets[dataset_two_id]["column_definitions"]
            for index, column_name in enumerate(dataset_one_new_column_names):
                original_column_name = dataset_one_original_column_names[index]
                column_definitions[column_name] = dataset_one_column_definitions[original_column_name]
            for index, column_name in enumerate(dataset_two_new_column_names):
                original_column_name = dataset_two_original_column_names[index]
                column_definitions[column_name] = dataset_two_column_definitions[original_column_name]

            # Update active datasets dictionary
            dataset_id = uuid.uuid4().hex
            status_string =  f"Successfully concatenated {dataset_one_id} and {dataset_two_id}"
            concatenation_string = f"Concatenated {dataset_one_id} and {dataset_two_id}"
            self.active_datasets[dataset_id] = {"dataset_id": dataset_id,
                                                "status": status_string,
                                                "dataset_description": concatenation_string,
                                                "dataset_filepath": "Concatenated dataset not saved locally",
                                                "dataset_df": concatenated_dataset,
                                                "descriptive_stats": descriptive_stats,
                                                "column_definitions": column_definitions}
            self.active_datasets.pop(dataset_one_id)
            self.active_datasets.pop(dataset_two_id)

            # Create ActiveDatasetsInfo object
            active_dataset_infos = [DatasetInfo(dataset_id=dataset_id,
                                                status=status_string,
                                                dataset_filepath="Concatenated dataset not saved locally",
                                                dataset_description=concatenation_string,
                                                dataset_descriptive_stats=descriptive_stats,
                                                dataset_column_definitions=json.dumps(column_definitions))]

            self._previous_tool_calls.append("concatenate_datasets_and_relabel_columns")
            active_dataset_infos = ActiveDatasetsInfo(dataset_infos=active_dataset_infos)
            return active_dataset_infos


        @tool
        def filter_by_column_value(requests: FilterColumnRequests) -> ActiveDatasetsInfo:
            """
            REQUIRED use cases:
                - Isolating a specific value or set of values from the dataset
		        - If the user's request refers to a subset of collects from a dataset with multiple collects
			        - For example: "What is the average value of X from the N collects furthest from the equator in dataset Y"
		        - If the user's request specifies that only certain column values should be considered
		        - If the user's request specifies or implies an analysis where only certain column values can be / should be considered

	        REQUIRED prerequisites:
		        - arrange_formatting_steps
		        - When selecting a specific collect, return_categorical_associations may be useful

            Args:
                - requests: A FilterColumnRequests Pydantic model containing a list of FilterColumnRequest models
                - Each FilterColumnRequest model contains:
                    - dataset_id: the id of the dataset
                    - selected_column_name: the column to filter on
                    - selected_column_values: a list of all the values to keep (rows where column_value in [values])

            Returns:
                - A new dataset, overwriting the old dataset, containing rows where the column_values are in selected_column_values for reach FilterColumnRequest
             """

            filter_requests = requests.requests
            request_returns = []

            for filter_request in filter_requests:
                dataset_id = filter_request.dataset_id
                selected_column_name = filter_request.selected_column_name
                selected_column_values = filter_request.selected_column_values

                tool_desc_string = f"Formatting agent is filtering dataset {dataset_id} for rows where the column {selected_column_name} is in {selected_column_values}"
                self.latest_sub_agent_tool_call.append(tool_desc_string)

                selected_dataset = self.active_datasets[dataset_id]["dataset_df"]
                selected_dataset_descriptive_stats = json.loads(self.active_datasets[dataset_id]["descriptive_stats"])
                selected_column = selected_dataset[selected_column_name]
                selected_column_dtype = selected_dataset_descriptive_stats[selected_column_name]["data_type"]

                # Coerce datatypes
                if selected_column_dtype == "float":
                    selected_column_values = [float(value) for value in selected_column_values]
                elif selected_column_dtype == "int":
                    selected_column_values = [int(value) for value in selected_column_values]
                elif selected_column_dtype == "datetime64":
                    selected_column_values = [pd.to_datetime(value, utc=True).to_datetime64() for
                                              value in selected_column_values]
                else: # Redundant just for clarify - if not float or int must be str
                    selected_column_values = [str(value) for value in selected_column_values]


                # Check that selected column values are in select column
                column_values = set(selected_column.dropna().unique())
                requested_values = set(selected_column_values)

                if requested_values.issubset(column_values):
                    # Filter
                    filtered_dataset = selected_dataset[selected_column.isin(selected_column_values)]

                    # Compute descriptive stats
                    filtered_dataset_descriptive_stats = return_descriptive_stats(filtered_dataset)

                    # Update self.active_datasets
                    self.active_datasets[dataset_id]["dataset_df"] = filtered_dataset.reset_index(drop=True)
                    self.active_datasets[dataset_id]["descriptive_stats"] = filtered_dataset_descriptive_stats

                    # Construct the status string
                    status_string = (
                        f"Successfully filtered dataset {dataset_id} where "
                        f"{selected_column_name} == {selected_column_values}. "
                    )

                    # Construct return struct
                    request_returns.append(
                        DatasetInfo(
                            dataset_id=dataset_id,
                            status=status_string,
                            dataset_filepath=self.active_datasets[dataset_id]["dataset_filepath"],
                            dataset_description=self.active_datasets[dataset_id]["dataset_description"],
                            dataset_descriptive_stats=filtered_dataset_descriptive_stats,
                            dataset_column_definitions=json.dumps(self.active_datasets[dataset_id]["column_definitions"]),
                        )
                    )

                else:
                    # Construct the status string
                    status_string = (
                        f"Error in filtering {dataset_id} where "
                        f"{selected_column_name} == {selected_column_values}. {selected_column_values} are not in {selected_column}. "
                        f"This may have occurred by using placeholder values provided in the formatting plan. Call return_categorical_associations to see "
                        f"available column values are try again."
                    )

                    # Construct return struct
                    request_returns.append(
                        DatasetInfo(
                            dataset_id=dataset_id,
                            status=status_string)
                    )


            self._previous_tool_calls.append("filter_by_column_value")
            filter_return = ActiveDatasetsInfo(dataset_infos=request_returns)

            return filter_return


        toolset = [arrange_formatting_steps, select_columns, monotonic_increasing_sort, return_categorical_associations,
                   filter_by_column_value, average_all_dataset_collects, interpolate_dataset_or_datasets, concatenate_datasets_and_relabel_columns]

        toolset_by_name = {t.name: t for t in toolset}

        return toolset, toolset_by_name

