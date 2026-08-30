# Today , I m going to Test my RAG pipeline using RAGAS based on Context Precision, Context Roll , Faithfulness.
from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_community.query_constructors.chroma import ChromaTranslator
# here the wrapper allows the RAGAS to use langchain embeddings and llm.
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import faithfulness, context_precision, context_recall
from ragas import evaluate
from datasets import Dataset
import os
import pandas as pd
from typing import List, Dict
from dotenv import load_dotenv, find_dotenv
from ragas.run_config import RunConfig
load_dotenv(find_dotenv())


def run_evaluation_benchmark():
    print("Initializing  Local Embeddings &  open AI gpt 120 Evalulator..")

    embeddings = HuggingFaceEmbeddings(
        model_name='sentence-transformers/all-MiniLM-L6-v2')
    evaluator_llm = ChatGroq(
        model="qwen/qwen3.8-27b",
        temperature=0,
        reasoning_effort="none",
    )
   # Basically , it creates a wrapper which helps the RAGAS to use the the Langchain objects specifically "ChatGroq" here.
    ragas_llm = LangchainLLMWrapper(evaluator_llm)
    # same has previous wrapper just it is for embeddings not for LLM.
    ragas_embeddings = LangchainEmbeddingsWrapper(embeddings)

    # load and chunk department pdf
    pdf_dir = "Day_16\\testing_pdfs"  # The directory of pdf department.
    if not os.path.exists(pdf_dir):
        print(f"[!] directory '{pdf_dir}' not found !")
        return

    print("Ingesting Documents into ChromaDB...")
    loader = DirectoryLoader(pdf_dir, glob='./*.pdf', loader_cls=PyPDFLoader)
    raw_text = loader.load()

    chunker = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    documents = chunker.split_documents(raw_text)

    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        # collection name here basically just use for oraganising so all the vector doesnt get mixed up
        collection_name='day_17_20q_benchmark'
    )
    # It will return three most relevant chunks
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    # Golden benchmark datasets ( 20 questions and ground truth)
    benchmark_data = [
        {
            "question": "What is the target MTTR for a P1 critical incident in Engineering, and what was the actual average MTTR achieved in FY2025?",
            "ground_truth": "The target MTTR for P1 incidents is under 45 minutes, and the FY2025 actual average achieved was 38 minutes."
        },
        {
            "question": "Which NCT executive leads the HR department, and what were the top two most frequently cited reasons for employee departure during FY2025 exit interviews?",
            "ground_truth": "The HR department is led by Dana Ilyas (Chief HR Officer). The top two cited reasons for departure in FY2025 exit interviews were relocation (29%) and compensation (24%)."
        },
        {
            "question": "For Project Aurora, what is the approved budget for Cloud Infrastructure Migration, and how does this differ from Engineering's overall projected FY2025 cloud spend?",
            "ground_truth": "The approved budget for Cloud Infrastructure Migration under Project Aurora is $7.1M. Engineering's overall projected cloud infrastructure spend for FY2025 is $9.4M."
        },
        {
            "question": "What specific PTO accrual rate applies to full-time employees with less than three years of tenure, and what portal must be used to submit PTO requests?",
            "ground_truth": "Full-time employees accrue 18 days of PTO annually (before reaching three years of tenure). PTO requests must be submitted through the Workday portal."
        },
        {
            "question": "What is the maximum dollar limit allowed for hotel expense reimbursements per night under NCT's travel policy, and what platform must employees use?",
            "ground_truth": "The hotel reimbursement limit is up to $220 per night, and all employee travel and expense reimbursements must be submitted via the Concur platform."
        },
        {
            "question": "What was the total approved Q3 FY2025 marketing budget, and how much of that total was specifically allocated to paid digital advertising for the v4.2 campaign?",
            "ground_truth": "The total approved Q3 FY2025 marketing budget was $2.4M, of which $480K was allocated to the Paid Digital channel (LinkedIn, Google) for the v4.2 launch campaign."
        },
        {
            "question": "How many net new hires were approved for Sales versus Marketing in the FY2025 headcount plan?",
            "ground_truth": "The Sales department was approved for 8 net new hires, while the Marketing department was approved for 3 net new hires."
        },
        {
            "question": "Who leads Project Aurora's engineering team, what are its three phases and timelines, what is its capital allocation, and what are its projected benefits?",
            "ground_truth": "Project Aurora is led by Priya Nandakumar (VP of Engineering). Its three phases are Foundation (Apr - Sep 2025), Migration (Aug 2025 - Jan 2026), and Optimization (Jan - Mar 2026). It has an approved capital allocation of $14.2M for FY2025. Upon completion, it is projected to reduce cloud infrastructure costs by 22% (by Q2 FY2026) and improve platform scalability by 35%."
        },
        {
            "question": "On what date did the Q3 All-Hands take place, where was it held, which departments co-managed logistics, what was the approved budget, and what major announcement occurred?",
            "ground_truth": "The Q3 All-Hands took place on September 18, 2025, at NCT's Denver headquarters. HR (led by Dana Ilyas) and Marketing (led by Tomás Reyes) co-managed event logistics and communications, while Finance approved a $410K budget for it. Engineering presented the formal announcement of the Cascade Insights v4.2 release during the event."
        },
        {
            "question": "How many engineers did Engineering request to hire for Project Aurora, what breakdown of specialized roles was requested, what was the approved budget allocation, what is hiring progress, and what work policy exception applies?",
            "ground_truth": "Engineering requested 12 additional engineers: 8 backend engineers specializing in distributed systems, 3 frontend engineers, and 1 DevOps/SRE engineer. Finance approved a $3.6M budget allocation for these 12 hires. As of the report, 5 positions have been filled with 7 in active pipelines targeting a Q4 FY2025 start date. On-call engineers receive a standing exception allowing them to work fully remote during on-call weeks."
        },
        {
            "question": "What specific compliance recommendation originated from NCT's June 2025 annual internal audit, which departments collaborated to implement it, and how was it integrated?",
            "ground_truth": "The audit recommended tighter controls around employee offboarding to ensure system access revocation occurs within 24 hours of termination. Finance worked with HR to formalize this requirement into the standard offboarding checklist, which HR verifies by providing documentation confirming 24-hour access revocation and accurate final compensation processing."
        },
        {
            "question": "On what exact date was Cascade Insights v4.2 released, what key technical performance improvement did it deliver, what projected pipeline influence is expected, and what external certification is used alongside its case studies?",
            "ground_truth": "Cascade Insights v4.2 was released on September 15, 2025. It delivered a 40%     improvement in dashboard load times. Finance projects $6.2M in influenced pipeline over the following two quarters from the launch campaign. The SOC 2 Type II recertification (completed by Finance in Q2 FY2025) is cited alongside v4.2 case studies in enterprise contract negotiations."
        },
        {
            "question": "What is the purpose of Engineering's $180K travel allowance approved by Finance, which two office locations are involved, and what are the standard expense policy rules for airfare and daily meals?",
            "ground_truth": "The $180K annual travel allowance funds quarterly in-person collaboration sessions between the Denver HQ and Austin satellite office teams working on Project Aurora. Standard travel rules require domestic airfare to be economy class booked 14+ days out, and meals are reimbursed at a per diem rate of $75/day."
        },
        {
            "question": "What total headcount growth is projected for NCT by the end of FY2025, what percentage increase does this represent, what are the current headcounts of HR and Marketing, and who leads each?",
            "ground_truth": "Total company headcount is projected to grow from 850 to 876 by the end of FY2025 (March 2026), representing a 3.1% increase. HR currently has 14 staff members and is led by Dana Ilyas (CHRO). Marketing currently has 38 staff members and is led by Tomás Reyes (VP of Marketing)."
        },
        {
            "question": "What was NCT's total operating budget for FY2025, and what exact percentage increase did this represent over FY2024?",
            "ground_truth": "NCT's total operating budget for FY2025 was $142.5M, representing an 11% increase over FY2024."
        },
        {
            "question": "What was NCT's mid-year employee engagement survey score for FY2025, what was the response rate, and what was the engagement score in the prior year?",
            "ground_truth": "The mid-year engagement survey achieved an 82% response rate with an overall engagement score of 7.8/10, up from 7.4/10 in the prior year."
        },
        {
            "question": "By what percentage did NCT exceed its Q2 revenue target according to the Finance update, and how did this impact the projected employee bonus multiplier?",
            "ground_truth": "NCT exceeded its Q2 revenue target by 6%, which increased the projected bonus multiplier from 1.0x to 1.15x for all eligible employees (pending final Q4 confirmation)."
        },
        {
            "question": "What is the target MTTR and actual FY2025 average MTTR for P2 and P3 incidents in Engineering?",
            "ground_truth": "For P2 (high) incidents, the target MTTR is 4 hours and the FY2025 actual average was 3.1 hours. For P3 (medium) incidents, the target MTTR is 2 business days and the FY2025 actual average was 1.4 days."
        },
        {
            "question": "What are the exact monthly employee costs and coverage levels for Medical (PPO), Dental, and Vision benefits at NCT?",
            "ground_truth": "Medical (PPO): 90% employer-paid, employee cost is $85/mo. Dental: 100% employer-paid, employee cost is $0/mo. Vision: 100% employer-paid, employee cost is $0/mo."
        },
        {
            "question": "What are the individual budget allocations for Email Nurture, Webinar Series, Content & SEO, and Analyst Relations in the Cascade Insights v4.2 launch campaign?",
            "ground_truth": "Email Nurture: $60K, Webinar Series: $120K, Content & SEO: $140K, Analyst Relations: $300K."
        }
    ]
    # here it means take question from each dictionaries and store each into questions variable.
    questions = [item["question"] for item in benchmark_data]
    # here it means take groudn truth from each dictionaries and store each ground_truth in small list in ground_truths vairable
    ground_truths = [item['ground_truth'] for item in benchmark_data]

    # Run RAG generation Loop
    print("Executing RAG retrieval and response generation for 20 benchmark questions")
    answers = []  # Start with empty list has nothing has been processed yet
    contexts = []  # same concept has above line

    # it takes the question one by one idx gives the number and q gives the question
    for idx, q in enumerate(questions, 1):
        print(f"  [{idx}/20] processing query")
        # We give retriever the questions so that retreiver find the relevant chunks and store it into matching_docs
        matching_docs = retriever.invoke(q)
        # so it extracts text from the chunks
        retreived_texts = [doc.page_content for doc in matching_docs]
        contexts.append(retreived_texts)

        context_block = "\n".join(retreived_texts)

        prompt = f"Answer strictly using the provided context. If unsure, state 'Insufficient Information'.\nContext:\n{context_block}\n\nQuestion: {q}\nAnswers:"

        response = evaluator_llm.invoke(prompt)
        answers.append(response.content)

    # Format into huggingface Dataset
    eval_dict = {
        "question": questions,
        "contexts": contexts,
        "answer": answers,
        "ground_truth": ground_truths
    }
    # It takes the dictionaries key value pair and make it into a proper dataset
    eval_Dataset = Dataset.from_dict(eval_dict)
    # Execute RAGAS Evalution
    print("\nRunning RAGAS evalution (faithfullness, precision,recall)...")
    run_config = RunConfig(
        # it give individual evaluation upto 300 seconds to avoid time out.
        timeout=300,
        # it controns how many evalution jobs RAGAS can run concurrently.
        max_workers=1,
        # IT defines the number of time RAGAS revaluate if it evalution failed first time.
        max_retries=3
    )
    eval_results = evaluate(
        dataset=eval_Dataset,
        llm=ragas_llm,
        embeddings=ragas_embeddings,
        metrics=[faithfulness, context_precision, context_recall],
        run_config=run_config

    )
    # Export print and result summary
    # Converting RAGAS results into pandas table for readability.
    results_df = eval_results.to_pandas()
    output_path = "Day_17/ragas_benchmark_results[3].csv"
    results_df.to_csv(output_path, index=False)

    print("\n" + "="*60)
    print("Day 17 RAG benchmark score")
    print("="*60)
    print(
        f" - Overall Faithfulness: {sum(eval_results['faithfulness']) / len(eval_results['faithfulness']):.4f}")
    print(
        f" - Overall Context Precision:  {sum(eval_results['context_precision']) / len(eval_results['context_precision']):.4f}")
    print(
        f" - Overall Context Recall:     {sum(eval_results['context_recall']) / len(eval_results['context_recall']):.4f}")
    print("="*60)
    print(f"Detailed report exported to :  {output_path}\n")


if __name__ == "__main__":
    run_evaluation_benchmark()
