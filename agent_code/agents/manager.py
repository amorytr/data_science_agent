from data_science_agent.agent_code.workbenches.management_and_prep_workbench import ManagementandPrepWorkbench
from data_science_agent.agent_code.agents.formatter import FormattingAgent
from data_science_agent.agent_code.agents.data_analyzer import AnalysisAgent
from data_science_agent.agent_code.agents.visualizer import VisualizationAgent
from langchain.messages import SystemMessage, HumanMessage, ToolMessage, AIMessage
from data_science_agent.agent_code.env_variables import openai_api_key
from langgraph.graph import StateGraph, START, END
from langchain.chat_models import init_chat_model
from langchain.messages import AnyMessage
from typing_extensions import Annotated
from langchain.tools import tool
from pydantic import BaseModel
from typing import Literal
import operator
import inspect
import pathlib
from data_science_agent.agent_code.support_functions.pydantic_models import (FormattingRequests,
                                                                             AnalysisRequests,
                                                                             VisualizationRequests)


class InternalState(BaseModel):
    messages: Annotated[list[AnyMessage], operator.add]
    llm_calls: int = 0


class ManagerAgent:
    def __init__(self, management_and_prep_workbench, debug_mode=False):

        # Set up the workbench environment
        self._workbench = management_and_prep_workbench

        # Set up the prompts
        with open(pathlib.Path(__file__).parents[1] / "prompts" / "manager_agent_prompt.txt") as prompt_file:
            self._manager_prompt = prompt_file.read()

        # Initialize up sub-agents
        self._formatting_agent = FormattingAgent(management_and_prep_workbench=self._workbench)
        self._analysis_agent = AnalysisAgent(management_and_prep_workbench=self._workbench)
        self._visualization_agent = VisualizationAgent(management_and_prep_workbench=self._workbench)

        # Set up tools
        self._toolset, self._toolset_by_name = self._return_tools()

        # Set up models
        self._base_model = init_chat_model(model="gpt-5.1", model_provider="openai", api_key=openai_api_key,
                                           temperature=0.0, top_p=1.0)
        self._tool_model = self._base_model.bind_tools(self._toolset)

        # Set up graph
        self._agent_builder = StateGraph(InternalState)
        self._agent_builder.add_edge(START, "_model_node")
        self._agent_builder.add_node("_model_node", self._model_node)
        self._agent_builder.add_conditional_edges("_model_node", self._tool_or_end_router, ["_tool_node", END])
        self._agent_builder.add_node("_tool_node", self._tool_node)
        self._agent_builder.add_edge("_tool_node", "_model_node")
        self._agent = self._agent_builder.compile()

        # Check for debug mode
        self._debug_mode = debug_mode

        # Build graph if in debug mode
        if self._debug_mode:
            graph = self._agent.get_graph()
            png_bytes = graph.draw_mermaid_png()

            with open(pathlib.Path(__file__).parents[2] / "Outputs" / "high_level_rendering.png", "wb") as image_rendering:
                image_rendering.write(png_bytes)

        self._chat_history: list[AnyMessage] = []

    def return_active_datasets(self):
        return self._workbench.active_datasets

    def return_chat_artifacts(self):
        return self._workbench.chat_artifacts

    def clear_chat_artifacts(self):
        self._workbench.chat_artifacts.clear()

    def return_latest_sub_agent_tool_call(self):
        return self._workbench.latest_sub_agent_tool_call

    def invoke_agent(self, user_query: str):
        # Build input state from prior conversation + new user message
        working_history = list(self._chat_history)
        working_history.append(HumanMessage(content=user_query))

        query_dict = {"messages": working_history}

        # Stream updates, and accumulate what happened this run
        new_messages: list[AnyMessage] = []
        for chunk in self._agent.stream(query_dict, stream_mode="updates"):
            for node_key, node_payload in chunk.items():
                msg_list = node_payload.get("messages", [])
                for msg in msg_list:
                    # (optional) strip for display only; don't mutate msg.content if you rely on tool parsing
                    yield {"node": node_key, "message": msg}
                    new_messages.append(msg)

        # Persist for next follow-up
        self._chat_history = working_history + new_messages


    # Define nodes
    def _model_node(self, state:InternalState) -> dict:
        """
        Model decides whether to call tools and, if so, which tools to call.
        """

        tool_system_message = SystemMessage(self._manager_prompt)
        message_list = [tool_system_message] + state.messages
        model_response = self._tool_model.invoke(message_list)
        model_call_return = {"messages": [model_response], "llm_calls": state.llm_calls + 1}

        return model_call_return


    def _tool_or_end_router(self, state:InternalState) -> Literal["_tool_node", END]:
        """
        Decide whether to execute any tools, or terminate
        """
        last_message = state.messages[-1]
        if last_message.tool_calls:
            return "_tool_node"
        else:
            return END


    def _tool_node(self, state:InternalState) -> dict:
        """
        Execute any tools called by the tool node
        """
        tool_results = []
        last_message = state.messages[-1]

        if last_message.tool_calls:
            tool_call = last_message.tool_calls[0]
            selected_tool = self._toolset_by_name[tool_call["name"]]
            tool_observation = selected_tool.invoke(tool_call["args"])
            tool_results.append(ToolMessage(content=tool_observation, tool_call_id=tool_call["id"]))

        return {"messages": tool_results}

    # Define the routing tools
    def _return_tools(self):

        formatting_tool_list_str = self._formatting_agent.return_tool_str()
        formatting_agent_desc = inspect.cleandoc("""
        Some user queries require data formatting before analysis can be performed.

        For example:
          - Comparing N number of features requires isolating N specific columns
          - Comparing two datasets often requires interpolation to convert to a common reference frame.

        Using the descriptive statistics provided for each dataset, call this function to route to the data
        standardization agent. Using values you provide from the descriptive statistics, the tools currently
        available to the data standardization agent are:

        {TOOL_LIST}

        Args:
          request: A Pydantic model containing:
            - user_query (verbatim copy of the user's request)
            - formatting_requests (a list of SingleFormattingRequest objects, each containing):
              - document_id (the identifier of the dataset to be formatted)
              - formatting_steps (a list of Step Pydantic objects describing the formatting operations to perform)
        """).format(TOOL_LIST=formatting_tool_list_str)

        @tool(description=formatting_agent_desc)
        def call_data_standardization_agent(request: FormattingRequests) -> str:

            formatting_agent_result = self._formatting_agent.invoke_agent(query_message=request)
            self._workbench.latest_sub_agent_tool_call.clear()
            return formatting_agent_result


        data_analysis_tool_str = self._analysis_agent.return_tool_str()
        data_analysis_agent_desc = inspect.cleandoc("""
        This tool can ONLY be called after call_data_standardization_agent(). Some user requests require data 
        analysis after data preparation to answer analytical queries beyond what is available in the datasets' 
        descriptive statistics. 
        
        Examples include: 
            - Computing correlation between different features in a single dataset or across multiple datasets
            - Executing mathematical operations like calculating the derivative of two features
            - Executing mathematical operations like k-means binning
            - Identifying distributions and outliers in the data 
        
        After calling the standardization agent, call this function to route the user's query for data analysis. The 
        data analysis agent currently has access to the following tools:
        
        {TOOL_LIST}
        
        Args:
          request: A Pydantic model containing:
            - chat_summary (a summary of the user query, chat history, and previous tool calls)
            - data_science_interpretation (an interpretation of what the user is asking for in terms of data science) 
            - formatting_requests (a list of SingleFormattingRequest objects, each containing):
              - document_id (the identifier of the dataset to be formatted)
              - formatting_steps (a list of Step Pydantic objects describing the formatting operations to perform)
        """).format(TOOL_LIST=data_analysis_tool_str)

        @tool(description=data_analysis_agent_desc)
        def call_analysis_agent(request: AnalysisRequests) -> str:

            analysis_agent_result = self._analysis_agent.invoke_agent(query_message=request)
            self._workbench.latest_sub_agent_tool_call.clear()
            return analysis_agent_result

        visualization_tool_str = self._visualization_agent.return_tool_str()
        visualization_agent_desc = inspect.cleandoc("""
        This cool can ONLY be called after call_analysis_agent(). The answer to some user requests may benefit from 
        data visualization. Based on the chat summary you provide, any visualization steps you recommend, and the 
        datasets available - the agent accessed through this tool: 
        
            - Determines whether the data should be visualized or not 
            - If data should be visualized, what data to visualize
            - How to visualize that data. 
        
        After calling the analysis agent, call this function to route the analysis for visualization. The visualization
        agent currently has access to the following tools: 
        
        {TOOL_LIST}
        
        Args: 
            request: A Pydantic model containing:
                - chat_summary (a summary of the user query, chat history, and previous tool calls)
                - visualization_requests (a list of SingleVisualizationRequest objects) each containing: 
                    - document_id (the identifier of the dataset to be visualization) 
                    - visualization_steps (a list of Step Pydantic objects describing the visualization operations to perform)
        """).format(TOOL_LIST=visualization_tool_str)
        @tool(description=visualization_agent_desc)
        def call_visualization_agent(request: VisualizationRequests) -> str:

            visualization_agent_result = self._visualization_agent.invoke_agent(query_message=request)
            return visualization_agent_result


        routing_tools = [call_data_standardization_agent, call_analysis_agent, call_visualization_agent]
        workbench_tools, workbench_tools_by_name = self._workbench.tool_factory()
        toolset = workbench_tools + routing_tools
        toolset_by_name = workbench_tools_by_name
        for t in routing_tools:
            toolset_by_name[t.name] = t

        return toolset, toolset_by_name



"""
workbench_obj = ManagementandPrepWorkbench()
test_agent = ManagerAgent(management_and_prep_workbench=workbench_obj, debug_mode=False)
#test_agent.invoke_agent(user_query="Can you return the average depth vs temperature profile across collects in the Alaska expedition?")
#test_agent.invoke_agent(user_query="Return the average depth vs temperature profile for the Alaska and Bermuda expeditions concatenated into a single df.")
#test_agent.invoke_agent(user_query="How is temperature correlated with depth in the Alaska expedition data?")
#test_agent.invoke_agent(user_query="What is the rate of change of the average depth vs temperature profile from the Bermuda expedition "
                                   #"and can you detect a clear thermocline??")
#test_agent.invoke_agent(user_query="Does the depth vs temperature profile from either the Alaska or Bermuda expedition have a clear thermocline?")
#test_agent.invoke_agent(user_query="Was the thermocline detected in the average depth vs temperature profiles from the three collects in the Bermuda expedition that were closest to the equator?")
#test_agent.invoke_agent(user_query="What are the descriptive statistics for the bermuda expedition? Show me in a single markdown table with units")
#test_agent.invoke_agent(user_query="See anything interesting the depth vs temperature profiles for the Alaska and Bermuda expeditions?")
#test_agent.invoke_agent(user_query="What are the descriptive stats for both temperature readings in the Bermuda dataset? Show me in markdown with units")
#test_agent.invoke_agent(user_query="yo what was the deepest depth detected during the Bermuda expedition?")
#test_agent.invoke_agent(user_query="Yo homie do me a solid - you see any correlation between the depth vs temp profile for the Alaska expedition and the Bermuda expedition?")
#test_agent.invoke_agent(user_query="I want to the three collects from the bermuda expedition closest to the equator averaged into a single dataframe and interpolated to evenly spaced depths")
#test_agent.invoke_agent(user_query="Can you detect the thermocline in the Bermuda expedition?")
for event in test_agent.invoke_agent(
    user_query="Is there any correlation between the depth vs temperature in the Alaska and Bermuda expeditions?"
):
    pass
#test_agent.invoke_agent(user_query="Compute the rate of change of temperature with depth from the most recent collect in the Alaska expedition without interpolation, and tell me whether the result is reliable.")
for active_dataset_key in workbench_obj.active_datasets:
    df = workbench_obj.active_datasets[active_dataset_key]["dataset_df"]
    print("")
    print("")
    print("")
    print("")
    df_len = len(df)
    print(df_len)
    print(df)


for visualization_obj in workbench_obj.chat_artifacts:
    print("VISUALIZATION DAWG HOMIE ")
    print(visualization_obj)
"""
