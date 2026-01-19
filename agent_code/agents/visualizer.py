from typing import Annotated
from pydantic import BaseModel
from langchain.messages import AnyMessage, SystemMessage, ToolMessage, HumanMessage
from data_science_agent.agent_code.workbenches.visualization_workbench import VisualizationWorkbench
import operator
import pathlib
from typing import Literal
from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph, START, END
from data_science_agent.agent_code.env_variables import openai_api_key

class InternalState(BaseModel):
    messages: Annotated[list[AnyMessage], operator.add]
    llm_calls: int = 0

class VisualizationAgent:
    def __init__(self, management_and_prep_workbench):

        # Set up workbench environment
        self._management_and_prep_workbench = management_and_prep_workbench
        self._visualization_workbench = VisualizationWorkbench(self._management_and_prep_workbench)

        #Set up prompts
        with open(pathlib.Path(__file__).parents[1] / "prompts" / "visualization_agent_prompt.txt") as prompt_file:
            self._visualization_agent_sys_prompt = prompt_file.read()

        # Set up toolboxes
        self._toolset, self._toolset_by_name = self._return_tools()

        # Set up models
        self._base_model = init_chat_model(model="gpt-5.1", model_provider="openai", api_key=openai_api_key)
        self._tool_model = self._base_model.bind_tools(self._toolset)

        # Set up graph
        self._agent_builder = StateGraph(InternalState)
        self._agent_builder.add_edge(START, "_model_node")
        self._agent_builder.add_node("_model_node", self._model_node)
        self._agent_builder.add_conditional_edges("_model_node", self._tool_or_end_router, ["_tool_node", END])
        self._agent_builder.add_node("_tool_node", self._tool_node)
        self._agent_builder.add_edge("_tool_node", "_model_node")
        self._agent = self._agent_builder.compile()


    def invoke_agent(self, query_message):
        active_dataset_infos = self._visualization_workbench.active_dataset_infos()
        request_from_manager = self._construct_graph_input(request_from_manager=query_message)

        # Invoke agent
        query_message = [HumanMessage(request_from_manager), HumanMessage(active_dataset_infos.model_dump_json())]

        messages = []
        for chunk in self._agent.stream({"messages": query_message}, stream_mode="updates"):
            for node_key in chunk:
                msg_list = chunk[node_key]["messages"]
                for msg in msg_list:
                    messages.append(msg)
                    msg.content = msg.content.strip()
                    msg.pretty_print()


        return "Visualization agent successful!"

    def _model_node(self, state: InternalState):
        """
        Model decides which tools to call
        """
        data_analysis_agent_sys_prompt = SystemMessage(self._visualization_agent_sys_prompt)
        message_list = [data_analysis_agent_sys_prompt] + state.messages
        model_response = self._tool_model.invoke(message_list)
        model_node_return = {"messages": [model_response], "llm_calls": state.llm_calls + 1}

        return model_node_return

    def _tool_or_end_router(self, state: InternalState) -> Literal["_tool_node", END]:
        """
        Decide whether to execute any tools, or terminate
        """
        last_message = state.messages[-1]
        if last_message.tool_calls:
            return "_tool_node"
        else:
            return END

    def _tool_node(self, state:InternalState):
        """
        Execute any tool calls specified by the _model_node
        """
        tool_results = []
        last_message = state.messages[-1]

        for tool_call in last_message.tool_calls:
            selected_tool = self._toolset_by_name[tool_call["name"]]
            try:
                tool_observation = selected_tool.invoke(tool_call["args"])
            except Exception as e:
                tool_observation = f"Execution of tool {tool_call['name']} failed due to error: {e}"
            tool_results.append(ToolMessage(content=tool_observation, tool_call_id=tool_call["id"]))

        return {"messages": tool_results}


    def _return_tools(self):
        toolset, toolset_by_name = self._visualization_workbench.tool_factory()
        return toolset, toolset_by_name


    def return_tool_str(self) -> str:
        """
        Used to externally return names of the tools the analysis agent has available
        """
        tool_names_and_descriptions = []
        description_template = ("Tool: {name} \n"
                                "Description: {description}")

        for tool in self._toolset:
            tool_name = tool.name
            tool_description = tool.description
            tool_description = tool_description[0: tool_description.index("Args")].strip()
            tool_string = description_template.format(name=tool_name, description=tool_description)
            tool_names_and_descriptions.append(tool_string)

        tool_names_and_descriptions_str = "\n".join(tool_names_and_descriptions)
        return tool_names_and_descriptions_str


    def _construct_graph_input(self, request_from_manager):

        lines = ["CHAT SUMMARY:", request_from_manager.chat_summary, "\n", "VISUALIZATION REQUESTS:"]

        for i, fr in enumerate(request_from_manager.visualization_requests, start=1):
            lines.append(f"{i}. Document ID: {fr.document_id}")
            for j, step in enumerate(fr.visualization_steps, start=1):
                lines.append(f"   {j}. {step.step}")
            lines.append("")

        request_string = "\n".join(lines)
        return request_string