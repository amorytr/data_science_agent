from pydantic import BaseModel
from typing import Literal

# Manager models
class Step(BaseModel):
    step: str

class SingleFormattingRequest(BaseModel):
    document_id: str
    formatting_steps: list[Step]

class FormattingRequests(BaseModel):
    user_query: str
    analysis_expectations: str
    formatting_requests: list[SingleFormattingRequest]

class SingleAnalysisRequest(BaseModel):
    document_id: str
    analysis_steps: list[Step]

class AnalysisRequests(BaseModel):
    chat_summary: str
    data_science_interpretation: str
    analysis_requests: list[SingleAnalysisRequest]

class SingleVisualizationRequest(BaseModel):
    document_id: str
    visualization_steps: list[Step]

class VisualizationRequests(BaseModel):
    chat_summary: str
    visualization_requests: list[SingleVisualizationRequest]

class BasicInfo(BaseModel):
    dataset_id: str
    dataset_description: str
    dataset_filepath: str

class SelectedDatasets(BaseModel):
    Datasets: list[BasicInfo]

class DatasetInfo(BaseModel):
    dataset_id: str = None
    load_status: str = None
    dataset_filepath: str = None
    dataset_description: str = None
    dataset_descriptive_stats: str = None
    dataset_column_definitions: str = None

class ActiveDatasetsInfo(BaseModel):
    dataset_infos: list[DatasetInfo]


# Formatter models
class SubsetSpecification(BaseModel):
    dataset_id: str
    selected_column_names: list[str]
    subset_description: str

class DatasetIDsandColumns(BaseModel):
    subset_specifications: list[SubsetSpecification]

class DatasetInfo(BaseModel):
    dataset_id: str = None
    status: str = None
    dataset_filepath: str = None
    dataset_description: str = None
    dataset_descriptive_stats: str = None
    dataset_column_definitions: str = None

class ActiveDatasetsInfo(BaseModel):
    dataset_infos: list[DatasetInfo]

class ReorderRequest(BaseModel):
    dataset_id: str
    reorder_column_name: str

class ReorderRequests(BaseModel):
    reorder_requests: list[ReorderRequest]

class CategoricalValueRequest(BaseModel):
    dataset_id: str
    selected_column_name: str

class CategoricalValueRequests(BaseModel):
    requests: list[CategoricalValueRequest]

class FilterColumnRequest(BaseModel):
    dataset_id: str
    selected_column_name: str
    selected_column_values: list[str]

class FilterColumnRequests(BaseModel):
    requests: list[FilterColumnRequest]

class CategoricalValueReturn(BaseModel):
    dataset_id: str
    selected_column_name: str
    categorical_values: list[str]

class CategoricalValueReturns(BaseModel):
    values: list[CategoricalValueReturn]

class CategoricalAssociationRequest(BaseModel):
    dataset_id: str
    selected_column_names: list[str]

class CategoricalAssociationRequests(BaseModel):
    requests: list[CategoricalAssociationRequest]

class CategoricalAssociationReturn (BaseModel):
    dataset_id: str
    categorical_associations: str

class CategoricalAssociationReturns(BaseModel):
    associations: list[CategoricalAssociationReturn]

class AverageCollectRequest(BaseModel):
    dataset_id: str
    selected_binning_column: str
    selected_categorical_columns: list[str]

class AverageCollectRequests(BaseModel):
    requests: list[AverageCollectRequest]

class InterpolationRequest(BaseModel):
    dataset_id: str
    interpolation_axis_column_name: str
    interpolation_axis_start: float
    interpolation_axis_end: float
    interpolation_axis_increment: int
    jointly_interpolate: bool = True

class InterpolationRequests(BaseModel):
    requests: list[InterpolationRequest]

class ConcatenationDatasetInfo(BaseModel):
    dataset_id: str
    dataset_original_column_names: list[str]
    dataset_new_column_names: list[str]

class ConcatenationRequest(BaseModel):
    dataset_one_info: ConcatenationDatasetInfo
    dataset_two_info: ConcatenationDatasetInfo
    concat_axis: Literal['columns', 'index'] = 'columns'

class RequiredInputs(BaseModel):
    input_name: str
    input_values: list[str]

class FormattingStep(BaseModel):
    step: Literal["arrange_formatting_steps", "select_columns", "monotonic_increasing_sort",
                  "return_categorical_associations", "average_all_dataset_collects",
                  "interpolate_dataset_or_datasets", "concatenate_datasets_and_relabel_columns", "filter_by_column_value"]
    required_columns: list[str]
    required_inputs: list[RequiredInputs]
    columns_remaining_after_step: list[str]

class DatasetFormattingSteps(BaseModel):
    dataset_id: str
    steps: list[FormattingStep]

class FormattingSteps(BaseModel):
    steps_per_dataset: list[DatasetFormattingSteps]


# Analysis models
class DatasetInfo(BaseModel):
    dataset_id: str = None
    status: str = None
    dataset_filepath: str = None
    dataset_description: str = None
    dataset_descriptive_stats: str = None
    dataset_column_definitions: str = None

class ActiveDatasetsInfo(BaseModel):
    dataset_infos: list[DatasetInfo]

class CorrelationColumns(BaseModel):
    dataset_id: str
    correlation_column_names: list[str]

class CorrelationRequest(BaseModel):
    request: list[CorrelationColumns]

class DerivationRequest(BaseModel):
    dataset_id: str
    derivative_of: str
    with_respect_to: str

class DerivationRequests(BaseModel):
    requests: list[DerivationRequest]

class AnalysisStep(BaseModel):
    step: Literal["arrange_analysis_steps", "compute_derivative", "compute_correlation"]
    #required_columns: list[str]
    #required_inputs: list[str]
    #columns_remaining_after_step: list[str]

class DatasetAnalysisSteps(BaseModel):
    dataset_id: str
    steps: list[AnalysisStep]

class AnalysisSteps(BaseModel):
    steps_per_dataset: list[DatasetAnalysisSteps]


# Visualization models
class AxisInfo(BaseModel):
    dataset_id: str
    column_name: str

class TwoColumnPlotRequest(BaseModel):
    x_axis_info: AxisInfo
    y_axis_info: AxisInfo


