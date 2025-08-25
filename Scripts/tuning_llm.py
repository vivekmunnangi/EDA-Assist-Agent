# Imports
import os
from google.colab import userdata
import langchain as lc
from langchain.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_mistralai.chat_models import ChatMistralAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.prompts import PromptTemplate
from langchain.agents import create_react_agent, Tool, AgentExecutor
from langchain_core.exceptions import OutputParserException
import time
from google.colab import auth
import pandas as pd
from datetime import datetime
import gspread
from google.auth import default
from oauth2client.client import GoogleCredentials
import numpy as np
from typing import List, Dict
import json
from typing import List, Dict, Tuple
from langchain.graphs import NetworkxEntityGraph
from langchain.chains import GraphQAChain
from langchain.graphs.networkx_graph import KnowledgeTriple
import networkx as nx
import matplotlib.pyplot as plt
from collections import defaultdict
import re




from langchain_community.document_loaders import PyPDFLoader
import langchain as lc
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from google.colab import userdata


# Load and Process Multiple Documents
# Eventually this will be updated to point to RAG directory of CEDS documents
# Would be helpful to have those CEDS documents classifed as "Strong" or "Weak" examples

document_paths = [
    "/content/indiana15_ceds_2023.pdf",
    "/content/eda_ceds_guidelines_2023.pdf"
]

documents = []
for path in document_paths:
    loader = PyPDFLoader(path)
    documents.extend(loader.load())

# Text Chunking and Vectorization
text_splitter = lc.text_splitter.RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
chunks = text_splitter.split_documents(documents)

embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vector_store = Chroma.from_documents(chunks, embedding_model)

# Initialize Mistral LLM
llm = ChatMistralAI(api_key=userdata.get('mistral_api'), model_name="mistral-large-latest")

# Set Up Retrieval-QA Chain for RAG
retriever = vector_store.as_retriever()

def dynamic_document_retrieval(query, context_doc=None):
    global retriever

    if context_doc:
        filtered_chunks = [chunk for chunk in chunks if context_doc.lower() in chunk.page_content.lower()]
        if not filtered_chunks:
            return {"output": "Context document not found."}

        filtered_vector_store = Chroma.from_documents(filtered_chunks, embedding_model)
        retriever = filtered_vector_store.as_retriever()
    else:
        retriever = vector_store.as_retriever()

    rag_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever, return_source_documents=True)
    return rag_chain({"query": query})

retrieval_tool = Tool(
    name="document_retriever",
    func=dynamic_document_retrieval,
    description="Retrieves information from selected documents on demand"
)





class CEDSKnowledgeGraph:
    def __init__(self, llm):
        """
        Initialize the CEDS Knowledge Graph

        Parameters:
        llm: The language model to use for extraction
        """
        self.llm = llm
        self.graph = NetworkxEntityGraph()
        self.entity_types = {
            'STRATEGY': ['goal', 'objective', 'action', 'initiative', 'priority'],
            'INDICATOR': ['metric', 'measure', 'indicator', 'statistic'],
            'REGION': ['county', 'city', 'area', 'district'],
            'STAKEHOLDER': ['organization', 'agency', 'partner', 'institution'],
            'RESOURCE': ['funding', 'grant', 'investment', 'resource']
        }

    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """Extract entities from text using structured prompts"""
        prompt = f"""
        Extract key entities from the following CEDS text. For each entity, classify it into one of these categories:
        - STRATEGY (goals, objectives, actions)
        - INDICATOR (metrics, measures, statistics)
        - REGION (geographic areas)
        - STAKEHOLDER (organizations, agencies)
        - RESOURCE (funding, investments)

        Text: {text}

        Format your response as:
        Category: Entity1, Entity2, etc.
        """

        try:
            response = self.llm.invoke(prompt)
            entities = defaultdict(list)

            # Parse the response into categories
            current_category = None
            for line in response.split('\n'):
                if ':' in line:
                    category, items = line.split(':')
                    entities[category.strip()] = [item.strip() for item in items.split(',')]

            return entities
        except Exception as e:
            print(f"Error extracting entities: {e}")
            return defaultdict(list)

    def extract_relationships(self, text: str, entities: Dict[str, List[str]]) -> List[KnowledgeTriple]:
        """Extract relationships between entities"""
        relationships = []

        # Generate relationship extraction prompts for each entity combination
        for head_category, head_entities in entities.items():
            for tail_category, tail_entities in entities.items():
                if head_category != tail_category:
                    prompt = f"""
                    Identify relationships between these {head_category} entities:
                    {', '.join(head_entities)}

                    And these {tail_category} entities:
                    {', '.join(tail_entities)}

                    From this text:
                    {text}

                    Format: Entity1 | Relationship | Entity2
                    """
                    try:
                        response = self.llm.invoke(prompt)
                        # Parse relationships from response
                        for line in response.split('\n'):
                            if '|' in line:
                                head, relation, tail = [x.strip() for x in line.split('|')]
                                relationships.append(KnowledgeTriple(
                                    head=head,
                                    relation=relation,
                                    tail=tail
                                ))
                    except Exception as e:
                        print(f"Error extracting relationships: {e}")

        return relationships

    def build_graph(self, documents: List[dict]) -> None:
        """Build knowledge graph from documents"""
        for doc in documents:
            # Extract entities from document
            entities = self.extract_entities(doc['content'])

            # Add entities to graph
            for category, entity_list in entities.items():
                for entity in entity_list:
                    self.graph.add_node(entity, entity_type=category)

            # Extract and add relationships
            relationships = self.extract_relationships(doc['content'], entities)
            for rel in relationships:
                self.graph.add_edge(rel.head, rel.tail, relation=rel.relation)

    def query_graph(self, query: str) -> str:
        """Query the knowledge graph"""
        chain = GraphQAChain.from_llm(
            llm=self.llm,
            graph=self.graph,
            verbose=True
        )
        try:
            return chain.invoke(query)
        except Exception as e:
            print(f"Error querying graph: {e}")
            return "Query could not be processed."

    def visualize_graph(self, output_path: str = 'ceds_graph.png'):
        """Visualize the knowledge graph"""
        plt.figure(figsize=(15, 10))

        # Create NetworkX graph
        G = self.graph
        color_map = {
            'STRATEGY': '#FF9999',
            'INDICATOR': '#99FF99',
            'REGION': '#9999FF',
            'STAKEHOLDER': '#FFFF99',
            'RESOURCE': '#FF99FF'
        }
        node_colors = [color_map.get(G.nodes[node].get('entity_type', ''), '#CCCCCC') for node in G.nodes()]

        pos = nx.spring_layout(G)
        nx.draw(G, pos, node_color=node_colors, with_labels=True, node_size=2000, font_size=8, font_weight='bold')
        edge_labels = nx.get_edge_attributes(G, 'relation')
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=6)

        plt.savefig(output_path, bbox_inches='tight', dpi=300)
        plt.close()

    def enhance_ceds_analysis():
        # Initialize knowledge graph with your existing LLM
        kg = CEDSKnowledgeGraph(llm)

        # Prepare documents for graph building
        documents = [
            {
                'content': ' '.join([doc.page_content for doc in documents]),
                'source': 'CEDS Documents'
            }
        ]

        # Build knowledge graph
        kg.build_graph(documents)

        # Example queries using the knowledge graph
        strategic_query = "What strategic goals are connected to economic indicators?"
        regional_query = "How do different regions compare in terms of their strategic priorities?"

        # Get insights from the graph
        strategic_insights = kg.query_graph(strategic_query)
        regional_insights = kg.query_graph(regional_query)

        # Visualize the graph
        kg.visualize_graph()

        return {
            'strategic_insights': strategic_insights,
            'regional_insights': regional_insights
        }

# Add to existing retrieval tool
kg_tool = Tool(
    name="knowledge_graph",
    func=lambda q: kg.query_graph(q),
    description="Query the CEDS knowledge graph for relationships and patterns"
)
kg = CEDSKnowledgeGraph(llm)




agent_prompt = PromptTemplate(
    input_variables=["query", "context_doc", "tools", "agent_scratchpad", "max_iterations", "tool_names"],
    template="""
    You are an assistant specializing in economic development insights. You have access to multiple documents in the CEDS database.

    You have access to the following {tools}:
    - Knowledge Graph Tool: Use this to identify relationships between entities, such as strategies, indicators, regions, stakeholders, or resources.
    - Document Retrieval Tool: Use this to find specific text or information within the documents to provide additional context or verification.

    Approach: the action to take, should be [{tool_names}]
    1. First, use the Knowledge Graph Tool to extract any entity relationships that might help answer the query. This may include extracting key entities such as economic indicators, regions, or strategies.
    2. Next, use the Document Retrieval Tool to retrieve additional context or supporting details from the CEDS documents to validate or enrich the answer.

    Response Format:
    - **Strategic Insights**: A concise summary of key findings from the query, based on the relationships and data extracted.
    - **Key Entities**: List of relevant entities (e.g., economic indicators, stakeholders) extracted from the documents.
    - **Relationships**: Identify relationships between these entities (e.g., how regional economic performance is tied to industry diversity).
    - **Recommendations**: Actionable insights and strategic recommendations based on the findings, tailored for the EDD planner.
    - **Context**: Provide any relevant additional context from the CEDS documents that support the findings.

    Thought: {agent_scratchpad}
    Query: {query}
    """
)


# Introduce a delay function with invoke for handling rate limits
def query_with_retry(query_func, query, retries=3, delay=1):
    attempt = 0
    while attempt < retries:
        try:
            return query_func(query)  # Try running the query function
        except Exception as e:
            attempt += 1
            if '429' in str(e):  # Check for rate limit error
                print(f"Rate limit exceeded. Retrying in {delay} seconds...")
                time.sleep(delay)
                delay *= 2  # Exponential backoff: double the delay each retry
            else:
                print(f"Unexpected error: {str(e)}")
                break
    return "Failed to process the query after multiple attempts."

# Create a function for querying using the enhanced CEDS knowledge graph
def agentic_query(query, kg, context_doc=None):
    # Initialize agent's input data
    input_data = {
        "query": query,
        "context_doc": context_doc,
        "agent_scratchpad": "",
        "max_iterations": 10  # You can adjust this based on your needs
    }

    # Step 1: Query the Knowledge Graph Tool for relationships
    kg_response = query_with_retry(kg.query_graph, query)  # Use the query_with_retry function
    knowledge_insight = kg_response if kg_response else "No relationships found."

    # Step 2: Enhance with Document Retrieval Tool
    retrieval_input = f"{query}\n\nContext from knowledge graph:\n{knowledge_insight}"
    retrieval_response = retrieval_tool.func(retrieval_input)

    # Combine insights from both tools for a final response
    combined_response = f"Knowledge Insight:\n{knowledge_insight}\n\nDocument Insight:\n{retrieval_response}"

    return combined_response



# Update tools list to include kg_tool
tools = [retrieval_tool, kg_tool]
agent = create_react_agent(tools=tools, llm=llm, prompt=agent_prompt)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    handle_parsing_errors=True,
    max_iterations=10
)


class CEDSAgentTester:
    def __init__(self, agent_function, sheet_name: str = "CEDS_Agent_Test_Results"):
        self.agent_function = agent_function
        self.sheet_name = sheet_name
        self.setup_google_sheets()

        # Initialize the knowledge graph
        self.kg = CEDSKnowledgeGraph(llm)

    def setup_google_sheets(self):
        """
        Set up connection to Google Sheets with proper authentication
        """
        try:
            # Authenticate Colab
            auth.authenticate_user()

            # Get Google Sheets credentials
            creds, _ = default()
            self.gc = gspread.authorize(creds)

            # Create or open spreadsheet
            try:
                self.sheet = self.gc.open(self.sheet_name)
            except:
                self.sheet = self.gc.create(self.sheet_name)

            # Setup main worksheet
            try:
                self.worksheet = self.sheet.worksheet("Test Results")
            except:
                self.worksheet = self.sheet.add_worksheet("Test Results", 1000, 8)  # 8 columns for all your fields
                headers = [
                    "Date", "Test ID", "Category", "Agent Prompt", "User Query", "Output", "Evaluation Score", "Notes"
                ]
                self.worksheet.insert_row(headers, 1)

            print(f"Successfully connected to sheet: {self.sheet_name}")

            # Test the connection with a sample write
            test_row = [
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "TEST_INIT", "Connection Test", "Default Prompt", "Test Query", "Test Response", 5, "Connection test successful"
            ]
            self.worksheet.append_row(test_row)
            print("Successfully verified connection with test write")

        except Exception as e:
            print(f"Error setting up Google Sheets: {str(e)}")
            raise e  # Re-raise the exception to handle it in the constructor

    def generate_test_cases(self) -> List[Dict]:
        """Generate a comprehensive set of test cases"""
        return [
            {
                "category": "Economy",
                "queries": [
                    "Economy: How have key economic indicators (GDP, job growth, industry diversity) changed over time in Indiana Region 15?"
                ]
            },
            # Uncomment and add more categories and queries if needed
            # {
            #     "category": "Housing",
            #     "queries": [
            #           "Housing: What are the trends in housing affordability, availability, and quality in Indiana Region 15?"
            #     ]
            # },
            # {
            #     "category": "Demography",
            #     "queries": [
            #          "Demography: How is the demographic composition of Indiana Region 15 changing, including age distribution, racial/ethnic diversity, and migration patterns?"
            #     ]
            # }
        ]

    def evaluate_response(self, response: str, category: str) -> tuple:
        """
        Evaluate the quality of the agent's response
        Returns score (1-5) and notes
        """
        metrics = {
            "length": len(response.split()) > 50,
            "relevance": any(word in response.lower() for word in category.lower().split()),
            "structure": response.count('.') > 2,
            "specificity": any(char.isdigit() for char in response)
        }

        score = sum(metrics.values()) + 1  # Base score of 1 plus metrics
        notes = []

        if not metrics["length"]:
            notes.append("Response too brief")
        if not metrics["relevance"]:
            notes.append("Low relevance to category")
        if not metrics["structure"]:
            notes.append("Poor response structure")
        if not metrics["specificity"]:
            notes.append("Lacks specific details")

        return score, "; ".join(notes) if notes else "Good response"

    def run_tests(self, num_iterations: int = 1):
        """
        Run the test suite multiple times and log results

        Parameters:
        num_iterations: Number of times to run each test case
        """
        test_cases = self.generate_test_cases()
        results = []

        for iteration in range(num_iterations):
            for test_case in test_cases:
                category = test_case["category"]
                for query in test_case["queries"]:
                    try:
                        # Run the agent
                        response = self.agent_function(query, self.kg)  # Pass the kg to agentic_query

                        # Evaluate the response
                        score, notes = self.evaluate_response(response, category)

                        # Prepare result row
                        result = {
                            "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "Test ID": f"TEST_{iteration}_{category.replace(' ', '')}",
                            "Category": category,
                            "Agent Prompt": "Default Agent Prompt",  # Update if you have multiple prompts
                            "User Query": query,
                            "Output": response,
                            "Evaluation Score": score,
                            "Notes": notes
                        }

                        # Add to results list
                        results.append(result)

                        # Log to Google Sheets
                        self.worksheet.append_row([
                            result["Date"],
                            result["Test ID"],
                            result["Category"],
                            result["Agent Prompt"],
                            result["User Query"],
                            result["Output"],
                            result["Evaluation Score"],
                            result["Notes"]
                        ])

                    except Exception as e:
                        print(f"Error running test for query '{query}': {str(e)}")

        return results

    def generate_performance_report(self, results: List[Dict]) -> Dict:
        """Generate a summary report of test results"""
        df = pd.DataFrame(results)

        report = {
            "total_tests": len(results),
            "average_score": df["Evaluation Score"].mean(),
            "score_distribution": df["Evaluation Score"].value_counts().to_dict(),
            "performance_by_category": df.groupby("Category")["Evaluation Score"].mean().to_dict(),
            "failed_tests": df[df["Evaluation Score"] < 3][["Category", "User Query", "Notes"]].to_dict('records'),
            "top_performing_tests": df[df["Evaluation Score"] >= 4][["Category", "User Query", "Notes"]].to_dict('records')
        }

        # Create performance summary worksheet
        try:
            summary_sheet = self.sheet.worksheet("Performance Summary")
            summary_sheet.clear()
        except:
            summary_sheet = self.sheet.add_worksheet("Performance Summary", 1000, 3)

        # Write summary to sheet
        summary_data = [
            ["Metric", "Value", "Details"],
            ["Total Tests", report["total_tests"], ""],
            ["Average Score", f"{report['average_score']:.2f}", ""],
            ["Score Distribution", "", json.dumps(report["score_distribution"])],
            ["Performance by Category", "", json.dumps(report["performance_by_category"])],
            ["Number of Failed Tests", len(report["failed_tests"]), ""],
            ["Number of High Performing Tests", len(report["top_performing_tests"]), ""]
        ]

        summary_sheet.update(values=summary_data, range_name='A1:C' + str(len(summary_data)))

        return report
    


    def initialize_testing():
    # Initialize the tester with agent function and knowledge graph
    tester = CEDSAgentTester(agentic_query)

    # Run the tests
    results = tester.run_tests(num_iterations=1)  # Run each test case once

    # Check if results are populated and contain necessary columns
    if not results:
        print("No results generated. Please check the agent function.")
        return tester, results, None

    try:
        # Generate the performance report from the results
        report = tester.generate_performance_report(results)
    except KeyError as e:
        print(f"Error in generating report: Missing column {str(e)} in results")
        return tester, results, None  # Return None if the report cannot be generated

    return tester, results, report


# Run the testing framework
tester, results, report = initialize_testing()

# Print summary metrics if report exists
if report:
    print("\nTesting Summary:")
    print(f"Total tests run: {report['total_tests']}")
    print(f"Average score: {report['average_score']:.2f}")
    print("\nPerformance by category:")
    for category, score in report['performance_by_category'].items():
        print(f"{category}: {score:.2f}")
else:
    print("No performance report generated due to missing data.")


