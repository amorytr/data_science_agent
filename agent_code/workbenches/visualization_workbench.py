
from langchain.tools import tool
import seaborn as sns
import matplotlib.pyplot as plt
from data_science_agent.agent_code.support_functions.pydantic_models import (DatasetInfo,
                                                                             ActiveDatasetsInfo,
                                                                             TwoColumnPlotRequest)
import json


class VisualizationWorkbench:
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
        def plot_two_columns(request: TwoColumnPlotRequest) -> str:
            """
            REQUIRED use cases:
                - Plotting one feature versus another (depth vs temperature, salinity vs density, etc)
            REQUIRED prerequisites:
                - None

            Args:
                - request: a TwoColumnPlotRequest pydantic object containing:
                    - x_axis_info: an AxisInfo pydantic object containing the independent variable info:
                        - dataset_id: the id of the dataset containing the column feature that will serve as the x axis
                        - column_name: the name of the column that will serve as the x axis
                    - y_axis_info: an AxisInfo pydantic object containing the dependent variable info:
                        - dataset_id: the id of the dataset containing the column feature that will serve as the y axis
                        - column_name: the name of the column that will serve as the y axis

            Returns:
                - Either a success message if the plotting was successful or an error message if the tool failed.
            """
            x_axis_info = request.x_axis_info
            x_axis_dataset_id = x_axis_info.dataset_id
            x_axis_column_name = x_axis_info.column_name

            y_axis_info = request.y_axis_info
            y_axis_dataset_id = y_axis_info.dataset_id
            y_axis_column_name = y_axis_info.column_name

            if x_axis_dataset_id == y_axis_dataset_id:
                dataset = self.active_datasets[x_axis_dataset_id]["dataset_df"]
                x_column = dataset[x_axis_column_name]
                y_column = dataset[y_axis_column_name]
                tool_str = f"Visualization agent is plotting {x_axis_column_name} against {y_axis_column_name} from {x_axis_dataset_id}... "
                self.latest_sub_agent_tool_call.append(tool_str)
            else:
                x_dataset = self.active_datasets[x_axis_dataset_id]["dataset_df"]
                x_column = x_dataset[x_axis_column_name]
                y_dataset = self.active_datasets[y_axis_dataset_id]["dataset_df"]
                y_column = y_dataset[y_axis_column_name]
                tool_str = f"Visualization agent is plotting {x_axis_column_name} from {x_axis_dataset_id} against {y_axis_column_name} from {y_axis_dataset_id}... "
                self.latest_sub_agent_tool_call.append(tool_str)

            two_column_plot_fig = plt.figure()
            plt.plot(x_column, y_column)
            plt.xlabel(x_axis_column_name)
            plt.ylabel(y_axis_column_name)
            self.chat_artifacts.append(two_column_plot_fig)

            return_string = "Tool plot_two_columns successful!"
            return return_string

        @tool
        def plot_correlation_matrix(dataset_id: str) -> str:
            """
            REQUIRED use cases:
                - When plotting correlation matrices, this is the tool you MUST use.
            REQUIRED prerequisites:
                - The dataset associated with dataset_id must ALREADY be a correlation matrix. This tool does NOT compute the correlation matrix. It just plots it.

            Args:
                - dataset_id: The id of the correlation matrix dataset

            Returns:
                - Either a success message if the plotting was successful or an error message if the tool failed.

            """

            correlation_matrix = self.active_datasets[dataset_id]["dataset_df"]
            correlation_matrix_fig = plt.figure()
            cmap = sns.diverging_palette(10, 240, s=20, l=85, as_cmap=True)
            sns.heatmap(correlation_matrix, annot=True, cmap=cmap, center=0, vmin=-1, vmax=1)

            self.chat_artifacts.append(correlation_matrix_fig)
            return_string = f"Successfully plotted correlation matrix {dataset_id}"
            plt.savefig('/Users/Work/Desktop/correlation_matrix.png')

            return return_string

        toolset = [plot_correlation_matrix, plot_two_columns]
        toolset_by_name = {t.name: t for t in toolset}

        return toolset, toolset_by_name




