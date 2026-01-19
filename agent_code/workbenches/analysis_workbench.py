from pydantic import BaseModel
from langchain.tools import tool
import json
import pandas as pd
import uuid
import numpy as np
from data_science_agent.agent_code.support_functions.formatting_functions import return_descriptive_stats
from data_science_agent.agent_code.support_functions.pydantic_models import (DatasetInfo,
                                                                             ActiveDatasetsInfo,
                                                                             CorrelationRequest,
                                                                             DerivationRequests,
                                                                             AnalysisSteps)


class AnalysisWorkbench:
    def __init__(self, management_and_prep_workbench):
        self.active_datasets = management_and_prep_workbench.active_datasets
        self.chat_artifacts = management_and_prep_workbench.chat_artifacts
        self.latest_sub_agent_tool_call = management_and_prep_workbench.latest_sub_agent_tool_call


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
        def arrange_analysis_steps(steps_per_dataset: AnalysisSteps) -> AnalysisSteps or str:
            """
            REQUIRED use cases:
                - This MUST be the first tool you call.
                - This tool MUST be called as a single tool call on ALL datasets passed to you by the manager
                - This tool MUST be called again if your previous attempt returned an error
                - Used to structure recommended analysis steps as a neat string and ensure necessary prerequisites and inputs are met
            REQUIRED prerequisites:
                - None

            Args:
                -steps_per_dataset: A Pydantic model containing a list of:
                    - dataset_id: the id of the relevant dataset
                    - steps: a list of formatting steps associated with dataset_id
                        - Each step contains:
                            - step: the name of the tool to be called
                    - ex: steps_per_dataset = [dataset_id=X, steps=[AnalysisStep(step=N...),...]]]
                    - ex: steps_per_dataset = [[dataset_id=Y, steps=[AnalysisStep(step=N...),...]],
                                               [dataset_id=Z, steps=[AnalysisStep(step=N...),...]]]

            Returns:
                - Formatting steps per dataset as a json string
            """

            """
            value_errors = []
            for dataset in steps_per_dataset.steps_per_dataset:
                dataset_id = dataset.dataset_id
                analysis_steps = dataset.steps
                remaining_columns = analysis_steps[0].columns_remaining_after_step
                previous_step = analysis_steps[0].step

                for step_index, step in enumerate(analysis_steps[1:]):
                    step_name = step.step
                    remaining_set = set(remaining_columns)
                    required_columns = step.required_columns
                    required_set = set(step.required_columns)

                    if required_set.issubset(remaining_set):
                        remaining_columns = step.columns_remaining_after_step
                        previous_step = step_name
                    else:
                        error_string = (
                            f" In dataset {dataset_id}, step: {step_name} requires {required_columns} however, the columns remaining after "
                            f"the previous step: {previous_step} were {remaining_columns}. Please revise plan and recall arrange_analysis_steps")
                        value_errors.append(error_string)
            if value_errors:
                error_observation = "\n".join(value_errors)
                return error_observation
            """
            #else:
            self.latest_sub_agent_tool_call.append("Analysis agent is validating its plan...")
            return steps_per_dataset

        @tool
        def compute_derivative(request: DerivationRequests) -> ActiveDatasetsInfo:
            """
            REQUIRED use cases:
                - Calculating the derivative or "rate of change" between two or more features in a SINGLE dataset
                - Calculating oceanographic properties that be identified through the derivative (ex: thermocline)
            REQUIRED prerequisites:
                - arrange_analysis_steps

            Args:
                - request: A DerivationRequests pydantic request which contains a list of DerivationRequest objects
                    - Each DerivationRequest object contains:
                        - A dataset_id specifying the id of the dataset to retrieve columns from
                        - A derivative_of field specifying the column to differentiate
                        - A with_respect_to field specifying the column with respect to which the derivative is taken

            Returns:
                - A new dataset containing an additional column for the specified derivative. Overwrites the original dataset.
            """


            active_dataset_infos = []
            derivation_requests = request.requests
            for request in derivation_requests:
                dataset_id = request.dataset_id
                dataset = self.active_datasets[dataset_id]["dataset_df"]
                derivative_of_name = request.derivative_of
                with_respect_to_name = request.with_respect_to

                analysis_str = f"Analysis agent is taking the derivative of {derivative_of_name} with respect to: {with_respect_to_name} in dataset {dataset_id}..."
                self.latest_sub_agent_tool_call.append(analysis_str)

                derivative_of = dataset[derivative_of_name].rolling(window=25, min_periods=1).mean().to_numpy()
                with_respect_to = dataset[with_respect_to_name].to_numpy()

                # Calculate the derivative
                derivative_of_with_respect_to = np.gradient(derivative_of, with_respect_to)

                # Update the dataset
                derivative_name_str = f"d_{derivative_of_name}_wrt_{with_respect_to_name}"
                dataset[derivative_name_str] = derivative_of_with_respect_to
                dataset = dataset.rename(columns={derivative_of_name: derivative_of_name+"_smoothed"})

                # Calculate the descriptive statistics and textual information
                status_string = f"Successfully calculated the derivative of {derivative_of_name} with respect to {with_respect_to_name}."
                dataset_descriptive_stats = return_descriptive_stats(dataset)
                dataset_description = (self.active_datasets[dataset_id]["dataset_description"] + "\n" 
                                       f"The column {derivative_of_name} has been smoothed and the derivative of "
                                       f"{derivative_of_name} with respect to {with_respect_to_name} has been calculated and appended to the dataset")

                # Compute the updated column definitions
                column_definitions = {}
                original_column_definitions = self.active_datasets[dataset_id]["column_definitions"]

                for column_name in dataset.columns:
                    if column_name in original_column_definitions:

                        if "_smoothed" in column_name:
                            original_name_end_index = column_name.index("_smoothed")
                            original_name = column_name[0:original_name_end_index]
                            column_definitions[column_name] = original_column_definitions[original_name]["column_definition"] + " (data has been smoothed)"
                        else:
                            column_definitions[column_name] = original_column_definitions[column_name]
                column_definitions[derivative_name_str] = f"Derivative of {derivative_of_name} with respect to {with_respect_to_name}"


                # Update the active_datasets registry
                self.active_datasets[dataset_id]["status"] = status_string
                self.active_datasets[dataset_id]["dataset_description"] = dataset_description
                self.active_datasets[dataset_id]["dataset_df"] = dataset
                self.active_datasets[dataset_id]["dataset_descriptive_stats"] = dataset_descriptive_stats
                self.active_datasets[dataset_id]["column_definitions"] = column_definitions


                # Create the return Pydantic object
                active_dataset_infos.append(DatasetInfo(dataset_id=dataset_id,
                                                        status=status_string,
                                                        dataset_filepath=self.active_datasets[dataset_id]["dataset_filepath"],
                                                        dataset_description=dataset_description,
                                                        dataset_descriptive_stats=dataset_descriptive_stats,
                                                        dataset_column_definitions=json.dumps(column_definitions)))

            active_dataset_infos = ActiveDatasetsInfo(dataset_infos=active_dataset_infos)
            return active_dataset_infos

        @tool
        def compute_correlation(request: CorrelationRequest) -> str:
            """
            Given a Pydantic object CorrelationRequest which contains a list of dataset_ids and associated
            column_names to be included in the correlation calculation, calculates the correlation matrix
            between the specified columns.

            For example:
                - requests = [CorrelationColumns(dataset_id=X, correlation_column_names=[salinty, pressure]] specifies a correlation calculation between salinity and pressure from dataset X
                - requests = [CorrelationColumns(dataset_id=X, correlation_column_names=[salinity]), CorrelationColumns(dataset_id=Y, correlation_column_names=[pressure])] specifies a correlation calculation between the salinity column from dataset X and the pressure column from dataset Y

            Important:
                - This tool only works if the columns selected for the correlation calculation are 1) numerical and 2) have the same number of observations (rows)
                - Correlate only the minimum number of columns to answer the users question. For example when correlation two depth vs temperature profiles, you actually only need to correlation the temperature columns if the depth profile is a shared axis.

            Args:
                - requests: A CorrelationRequest pydantic request which contains a list of CorrelationColumns pydantic objects
                    - Each CorrelationColumn object contains:
                        - A dataset_id specifying the id of the dataset to retrieve columns from
                        - A list of correlation_column_names specifying the columns to retrieve from the dataset with dataset_id to use in the correlation calculation
            """

            correlation_request = request.request
            correlation_columns = pd.DataFrame()
            for dataset_request in correlation_request:
                dataset_id = dataset_request.dataset_id
                dataset = self.active_datasets[dataset_id]["dataset_df"]
                correlation_columns = pd.concat([correlation_columns,
                                                 dataset[dataset_request.correlation_column_names]], axis=1).copy()

            correlation_matrix = correlation_columns.corr()
            correlation_matrix_csv = correlation_columns.corr().to_csv()

            correlation_column_str = ", ".join(correlation_matrix.columns)
            analysis_str = f"Analysis agent is correlating columns {correlation_column_str}..."
            self.latest_sub_agent_tool_call.append(analysis_str)

            # Update the active datasets registry
            correlation_dataset_id = uuid.uuid4().hex
            correlation_status_string = "Successfully computed correlation matrix with columns: " + str(correlation_matrix.columns)
            correlation_description = "Correlation matrix for: " + str(correlation_matrix.columns)
            self.active_datasets[correlation_dataset_id] = {"dataset_id": correlation_dataset_id,
                                                            "status": correlation_status_string,
                                                            "dataset_description": correlation_description,
                                                            "dataset_df": correlation_matrix,
                                                            "plot": True}


            return correlation_matrix_csv

        toolset = [arrange_analysis_steps, compute_correlation, compute_derivative]
        toolset_by_name = {t.name: t for t in toolset}

        return toolset, toolset_by_name







