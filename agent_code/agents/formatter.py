import pathlib
from langchain.chat_models import init_chat_model
from data_science_agent.agent_code.workbenches.formatting_workbench import FormattingWorkbench
from data_science_agent.agent_code.env_variables import openai_api_key
from langchain.messages import AnyMessage, SystemMessage, HumanMessage, ToolMessage
from typing_extensions import Annotated
import operator
from typing import Literal
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel
import copy

# Define state schema
class InternalState(BaseModel):
    messages: Annotated[list[AnyMessage], operator.add]
    llm_calls: int = 0


class FormattingAgent:
    def __init__(self, management_and_prep_workbench):

        # Set up workbenches
        self._management_and_prep_workbench = management_and_prep_workbench
        self._formatting_workbench = FormattingWorkbench(management_and_prep_workbench=self._management_and_prep_workbench)

        # Set up prompts
        with open(pathlib.Path(__file__).parents[1] / "prompts" / "formatting_agent_prompt.txt") as prompt_file:
            self._formatting_agent_sys_prompt = prompt_file.read()

        # Set up tools
        self._toolset, self._toolset_by_name = self._return_tools()

        # Set up models
        self._base_model = init_chat_model(model="gpt-5.1", model_provider="openai", api_key=openai_api_key)
        self._tool_model = self._base_model.bind_tools(self._toolset)

        # Assemble the graph
        self._agent_builder = StateGraph(InternalState)
        self._agent_builder.add_edge(START, "_model_node")
        self._agent_builder.add_node("_model_node", self._model_node)
        self._agent_builder.add_conditional_edges("_model_node", self._tool_model_or_end_router,["_tool_node", "_model_node", END])
        self._agent_builder.add_node("_tool_node", self._tool_node)
        self._agent_builder.add_edge("_tool_node", "_model_node")

        # Compile the agent
        self._agent = self._agent_builder.compile()


    def invoke_agent(self, query_message):

        active_dataset_infos = self._formatting_workbench.active_dataset_infos()
        request_from_manager = self._construct_graph_input(query_message)
        query_message = [HumanMessage(request_from_manager), HumanMessage(active_dataset_infos.model_dump_json())]

        messages = []
        for chunk in self._agent.stream({"messages": query_message}, stream_mode="updates"):
            for node_key in chunk:
                msg_list = chunk[node_key]["messages"]
                for msg in msg_list:
                    messages.append(msg)
                    msg.content = msg.content.strip()
                    msg.pretty_print()


        # After graph return
        last_message = messages[-1]
        last_message_content = last_message.content
        if "failed" in last_message.content:
            return f"Execution of formatting agent failed. {last_message_content}"
        else:
            # Find the most recent tool call and return the content
            penultimate_msg = messages[-2]
            penultimate_msg_content = penultimate_msg.content
            default_message = f"Execution of formatting agent successful. {penultimate_msg_content}"
            for message in reversed(messages):
                if isinstance(message, ToolMessage):
                    tool_observation = message.content
                    return f"Execution of formatting agent successful. Observation: {tool_observation}"
                else:
                    continue



    def _model_node(self, state:InternalState) -> dict:
        """
        Model decides which tools to call
        """
        # Construct the query

        formatting_agent_sys_prompt = SystemMessage(self._formatting_agent_sys_prompt)
        message_list = [formatting_agent_sys_prompt] + state.messages
        model_response = self._tool_model.invoke(message_list)
        model_node_return = {"messages": [model_response], "llm_calls": state.llm_calls+1}

        return model_node_return


    def _tool_model_or_end_router(self, state:InternalState) -> Literal["_tool_node", "_model_node", END]:
        last_message = state.messages[-1]
        if last_message.tool_calls:
            return "_tool_node"
        else:
            if "RETURN TO MANAGER NODE" in last_message.content:
                return END
            else:
                return "_model_node"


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


    # Define class tool for constructing the toolset
    def _return_tools(self):
        """
        Used to return tools internally to bind to the chat model
        """
        workbench_tools, workbench_tools_by_name = self._formatting_workbench.tool_factory()
        return workbench_tools, workbench_tools_by_name

    # Define class tool for externally returning the names of available tools
    def return_tool_str(self):
        """
        Used to return externally names of the tools the formatting agent has available
        """
        tool_names_and_descriptions = []
        description_template = ("Tool: {name} \n"
                           "Description: {description}")

        for tool in self._toolset:
            name = tool.name
            description = tool.description
            description = description[0: description.index("Args")].strip()
            description_str = description_template.format(name=name, description=description)
            tool_names_and_descriptions.append(description_str)

        tool_names_and_descriptions_str = "\n".join(tool_names_and_descriptions)
        return tool_names_and_descriptions_str

    def _construct_graph_input(self, request_from_manager):

        lines = ["CHAT SUMMARY:", request_from_manager.user_query,
                 "ANALYSIS EXPECTATIONS:", request_from_manager.analysis_expectations, "", "FORMATTING REQUESTS:"]

        for i, fr in enumerate(request_from_manager.formatting_requests, start=1):
            lines.append(f"{i}. Document ID: {fr.document_id}")
            for j, step in enumerate(fr.formatting_steps, start=1):
                lines.append(f"   {j}. {step.step}")
            lines.append("")

        request_string = "\n".join(lines)
        return request_string