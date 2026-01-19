import pathlib
import pandas as pd
from pydantic import BaseModel
from data_science_agent.agent_code.support_functions.formatting_functions import format_document_list, return_descriptive_stats
from data_science_agent.agent_code.env_variables import openai_api_key, astra_api_key, astra_api_endpoint
from langchain.messages import SystemMessage, HumanMessage, AIMessage
from langchain_astradb import AstraDBVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain.chat_models import init_chat_model
from langchain.tools import tool
import json
import inspect
from data_science_agent.agent_code.support_functions.pydantic_models import (DatasetInfo,
                                                                             BasicInfo,
                                                                             ActiveDatasetsInfo,
                                                                             SelectedDatasets)
import uuid



class ManagementandPrepWorkbench:
    def __init__(self):
        self.active_datasets = {}
        self.chat_artifacts = []
        self.latest_sub_agent_tool_call = []
        self.sub_agent_tool_calls = {}
        #self._vector_store = AstraDBVectorStore(collection_name="expedition_test_data",
                                                #embedding=OpenAIEmbeddings(api_key=openai_api_key, model="text-embedding-3-large"),
                                                #api_endpoint=astra_api_endpoint,
                                                #token=astra_api_key)
        self._workbench_base_llm = init_chat_model(model="gpt-5.1", model_provider="openai", api_key=openai_api_key)
        self._selection_model = self._workbench_base_llm.with_structured_output(schema=SelectedDatasets, strict=True)


    def _select_relevant_datasets(self, user_query: str, dataset_string: str = None) -> SelectedDatasets:
        """
        Given a user query and a dataset JSON string containing dataset descriptions and associated filepaths for
        retrieval, select the most relevant datasets(s) and load them into the workbench environment.

        Args:
            user_query: The question asked by the user
            dataset_string: a JSON string containing one or more dataset descriptions and associated filepaths for retrieval
        """

        dataset_return_infos = []
        lower_string_standardization = user_query.lower()
        if "alaska" in lower_string_standardization:
            dataset_id = uuid.uuid4().hex + " (Alaska)"
            dataset_description = inspect.cleandoc("""This dataset contains CTD (temperature, salinity, and fluorescence) from bi-weekly vertical
                                                      profiles in Resurrection Bay, Alaska from January to March 2023.
                                                      The Gulf of Alaska is a highly seasonal environment that is characterized by an order-of-
                                                      magnitude increase in copepod biomass in the photic zone between winter and spring. The study
                                                      focused on copepod recruitment tocharacterize species-specific naupliar production. Concurrent
                                                      environmental monitoring included approximately bi-weekly vertical profiles of temperature,
                                                      salinity and fluorescence were recorded at an established station (RES2.5) in Resurrection Bay,
                                                      AK. Day-trips aboard the R/V Nanuq were conducted approximately bi-weekly in Resurrection
                                                      Bay, AK during January to March, 2023.
                                                      Samples were collected in Resurrection Bay within the inner basin at RES2.5 (60° 1.5’ N, 149°
                                                      21.5’ W; 298 m deep) at approximately biweekly intervals aboard the R/V Nanuq between
                                                      January 5th and March 24th, 2023.
                                                      Collection and sample processing are described in detail in Block (2024). Vertical profiles of
                                                      water temperature, salinity, and fluorescence were measured from 280 m to the surface using a
                                                      CTD (SBE25 SeaLogger) and WetLabs chlorophyll α fluorometer mounted on an SBE55 rosette
                                                      with six 4-L Niskin Bottles. Water was collected at discrete depths (surface, 10, 20, 30, 40, 50,
                                                      150, and 280 m) for characterization of thephytoplankton and microzooplankton community.
                                                      Two casts were required to collect all water samples.""")
            dataset_filepath = "/Users/Work/Desktop/OceanX/Agents/data_science_agent/raw_data/Regions/Alaska/dataset_1/raw_data/954156_v1_ctd.csv"
            dataset_info = BasicInfo(dataset_id=dataset_id,
                                     dataset_description=dataset_description,
                                     dataset_filepath=dataset_filepath)
            dataset_return_infos.append(dataset_info)

        if "bermuda" in lower_string_standardization:
            dataset_id = uuid.uuid4().hex + " (Bermuda)"
            dataset_description = inspect.cleandoc("""This dataset contains CTD data from R/V Atlantic Explorer cruise AE2207 to the Bermuda
                                                      Atlantic Time Series (BATS) station in April 2022. CTD packages with Niskin rosettes were
                                                      deployed to 300 meters with the exception of two deep casts: C01 to 2000 meters (where PAR
                                                      sensor was removed) and C13 to 1000 meters. Casts are identified by two-digit ids preceded by a
                                                      C, so that C01 is the first cast and C10 is the tenth cast etc.""")
            dataset_filepath = "/Users/Work/Desktop/OceanX/Agents/data_science_agent/raw_data/Regions/Bermuda/dataset_1/raw_data/AE2207_ctd_unprocessed.csv"
            dataset_info = BasicInfo(dataset_id=dataset_id,
                                     dataset_description=dataset_description,
                                     dataset_filepath=dataset_filepath)
            dataset_return_infos.append(dataset_info)

        selected_datasets = SelectedDatasets(Datasets=dataset_return_infos)
        return selected_datasets



    def _load_datasets(self, datasets: SelectedDatasets) -> dict:
        """
        Loads the selected dataset into a pandas dataframe, computes descriptive statistics,
        retrieves column definitions and saves info the workbench environment. Returns a dictionary where the keys
        are the dataset ids and the content is a success (if the dataset was loaded, saved, and parsed correctly)
        or failure message.

        Args:
            datasets: A Pydantic model of datasets to load. Specifically a list of Pydantic dataset models each with
            a dataset_id, dataset_description, and dataset_filepath.
        """
        dataset_list = datasets.Datasets
        dataset_return = {}
        for dataset in dataset_list:
            dataset_id = dataset.dataset_id
            dataset_description = dataset.dataset_description
            dataset_filepath_str = dataset.dataset_filepath
            try:
                dataset_df = pd.read_csv(dataset_filepath_str)

                # TODO:: CAST all dtypes to acceptable set

                # Compute descriptive statistics
                descriptive_stats = return_descriptive_stats(dataset_df)

                # Return column definitions
                dataset_filepath = pathlib.Path(dataset_filepath_str)
                column_definitions = ""

                for file in pathlib.Path(dataset_filepath).parent.iterdir():
                    if file.resolve() != dataset_filepath.resolve() and file.name.endswith(".csv"):
                        column_definitions = file
                column_definitions = pd.read_csv(column_definitions)
                column_definitions.index = ["column_definition"]
                column_definitions = json.loads(column_definitions.to_json())

                # Construct status string
                status_string = f"Successfully loaded dataset {dataset_id} and saved to workbench."

                # Update workbench 
                self.active_datasets[dataset_id] = {"dataset_id": dataset_id,
                                                    "status": status_string,
                                                    "dataset_description": dataset_description,
                                                    "dataset_filepath": dataset_filepath_str,
                                                    "dataset_df": dataset_df,
                                                    "descriptive_stats": descriptive_stats,
                                                    "column_definitions": column_definitions}

                return_string = f"Successfully loaded and saved dataset {dataset_id} to the workbench"
                dataset_return[dataset_id] = return_string

            except Exception as e:
                return_string = f"Failed to load and save dataset {dataset_id} because {e}"
                dataset_return[dataset_id] = return_string

        return dataset_return


    def tool_factory(self):

        @tool
        def retrieve_and_load_relevant_datasets(user_query: str) -> ActiveDatasetsInfo:
            """
            If the user message requests analysis on specific datasets, first use this tool to retrieve descriptions
            and associated filepaths of semantically relevant datasets from a remote vector database.

            Args:
                user_query: The question asked by the user
            """
            # Retrieve possible datasets
            #relevant_datasets = format_document_list(self._vector_store.similarity_search(user_query, k=5))

            # Select the most relevant datasets
            #selected_datasets = self._select_relevant_datasets(user_query, relevant_datasets)
            selected_datasets = self._select_relevant_datasets(user_query)

            # Load them into the workbench environment
            dataset_load_status = self._load_datasets(selected_datasets)
            
            # Construct return pydantic object
            dataset_infos = []
            for dataset_id in self.active_datasets:
                if "Successfully" in dataset_load_status[dataset_id]:
                    dataset_infos.append(DatasetInfo(dataset_id=dataset_id,
                                                     load_status=dataset_load_status[dataset_id],
                                                     dataset_filepath=self.active_datasets[dataset_id]["dataset_filepath"],
                                                     dataset_description=self.active_datasets[dataset_id]["dataset_description"],
                                                     dataset_descriptive_stats=self.active_datasets[dataset_id]["descriptive_stats"],
                                                     dataset_column_definitions=json.dumps(self.active_datasets[dataset_id]["column_definitions"])))
                else:
                    dataset_infos.append(DatasetInfo(dataset_id=dataset_id,
                                                     load_status=dataset_load_status[dataset_id]))

            return_info = ActiveDatasetsInfo(dataset_infos=dataset_infos)

            return return_info


        tool_set = [retrieve_and_load_relevant_datasets]
        tool_set_by_name = {t.name: t for t in tool_set}

        return tool_set, tool_set_by_name
