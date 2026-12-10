from pathlib import Path
from typing import List, Any
from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader
from langchain_community.document_loaders import Docx2txtLoader
from langchain_community.document_loaders.excel import UnstructuredExcelLoader
from langchain_community.document_loaders import JSONLoader


def load_documents(data_directory: str) -> List[Any]:
    """
    Load all supported files from the data directory and convert to LangChain document structure.
    Supported: PDF, TXT, CSV, Excel, Word, JSON
    """
    loaders = {
        ".pdf": PyPDFLoader,
        ".txt": TextLoader,
        ".csv": CSVLoader,
        ".xlsx": UnstructuredExcelLoader,
        ".xls": UnstructuredExcelLoader,
        ".docx": Docx2txtLoader,
    }

    data_path = Path(data_directory).resolve()
    documents = []

    # PDF files
    pdf_files = list(data_path.glob("**/*.pdf"))
    for pdf_file in pdf_files:
        try:
            loader = PyPDFLoader(str(pdf_file))
            documents.extend(loader.load())
        except Exception as exc:
            print(f"Error loading {pdf_file}: {exc}")

    # Text files
    txt_files = list(data_path.glob("**/*.txt"))
    for txt_file in txt_files:
        try:
            loader = TextLoader(str(txt_file))
            documents.extend(loader.load())
        except Exception as exc:
            print(f"Error loading {txt_file}: {exc}")

    # CSV files
    csv_files = list(data_path.glob("**/*.csv"))
    for csv_file in csv_files:
        try:
            loader = CSVLoader(str(csv_file))
            documents.extend(loader.load())
        except Exception as exc:
            print(f"Error loading {csv_file}: {exc}")

    # Excel files
    excel_files = list(data_path.glob("**/*.xlsx")) + \
        list(data_path.glob("**/*.xls"))
    for excel_file in excel_files:
        try:
            loader = UnstructuredExcelLoader(str(excel_file))
            documents.extend(loader.load())
        except Exception as exc:
            print(f"Error loading {excel_file}: {exc}")

    # Word files
    word_files = list(data_path.glob("**/*.docx")) + \
        list(data_path.glob("**/*.doc"))
    for word_file in word_files:
        try:
            loader = Docx2txtLoader(str(word_file))
            documents.extend(loader.load())
        except Exception as exc:
            print(f"Error loading {word_file}: {exc}")

    # JSON files
    json_files = list(data_path.glob("**/*.json"))
    for json_file in json_files:
        try:
            loader = JSONLoader(
                file_path=str(json_file),
                jq_schema=".",
                text_content=False,
            )
            documents.extend(loader.load())
        except Exception as exc:
            print(f"Error loading {json_file}: {exc}")

    return documents


if __name__ == "__main__":
    documents = load_documents("../../data")
    print(f"Loaded {len(documents)} documents.")
