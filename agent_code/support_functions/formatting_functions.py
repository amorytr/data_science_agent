import json
from pydantic import BaseModel
from data_science_agent.agent_code.env_variables import openai_api_key
from openai import OpenAI
import hashlib
import pandas as pd
from pandas.api.types import is_integer_dtype, is_complex_dtype, is_string_dtype, is_datetime64_any_dtype

# Construct openAI client
openai_client = OpenAI()

class DocumentJSON(BaseModel):
    dataset_id: str
    dataset_region: str
    dataset_description: str
    dataset_filepath: str


def return_descriptive_stats(dataset):
    
    dataset_dict = json.loads(dataset.describe(include="all").to_json())

    for column_name in dataset:

        if "top" in dataset_dict[column_name]:
            dataset_dict[column_name].pop("top")
        if "freq" in dataset_dict[column_name]:
            dataset_dict[column_name].pop("freq")

        # Now calculate additional fields you want
        column_data = dataset[column_name]
        unique_column_entries = column_data.nunique()
        if pd.to_numeric(column_data, errors="coerce").notna().all():

            # First check the dtype
            if is_integer_dtype(column_data):
                column_data_type = "int"
            else: # Float by default - ignoring complex for now TODO:: ADD COMPLEX CHECK
                column_data_type = "float"

            # Check ordering of the data
            if column_data.is_monotonic_decreasing:
                order_type = "Data is numeric and order is monotonic_decreasing"
            elif column_data.is_monotonic_increasing:
                order_type = "Data is numeric and order is monotonic_increasing"
            else:
                order_type = "Data is not ordered."
        else:
            if is_datetime64_any_dtype(column_data):
                column_data_type = "datetime64"
            else:
                column_data_type = "str"

            order_type = "Data is non-numeric"

        # Add to the dictionary
        dataset_dict[column_name]["data_type"] = str(column_data_type)
        dataset_dict[column_name]["unique"] = str(unique_column_entries)
        dataset_dict[column_name]["data_ordering"] = order_type

    descriptive_statistics_json = json.dumps(dataset_dict, indent=2)

    return descriptive_statistics_json

def format_document_list(documents: list) -> str:

    return_dict = {}
    unique_paths = {}
    # Group duplicate sources
    for document in documents:
        if document.metadata["dataset_path"] in unique_paths:
            unique_paths[document.metadata["dataset_path"]].append(document)
        else:
            unique_paths[document.metadata["dataset_path"]] = [document]

    # Construct return dictionary
    for dataset_path in unique_paths:

        chunk_ids = sorted(document.id for document in unique_paths[dataset_path])
        joined_ids = "|".join(chunk_ids)
        dataset_id = hashlib.sha256(joined_ids.encode("utf-8")).hexdigest()

        description = ""
        for document in unique_paths[dataset_path]:
            description += document.page_content

        # Construct summary
        summary_response = openai_client.responses.create(
            model="gpt-5-nano",
            input="Succinctly summarize (max 4 sentences) the following text: " + description
        )

        # Construct document json
        target_doc = unique_paths[dataset_path][0]
        document_json = DocumentJSON(dataset_id=dataset_id,
                                     dataset_region=target_doc.metadata["expedition_region"],
                                     dataset_description=summary_response.output_text,
                                     dataset_filepath=target_doc.metadata["dataset_path"])

        return_dict[dataset_id] = document_json.model_dump_json()

    return json.dumps(return_dict)
