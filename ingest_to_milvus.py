import argparse
from pathlib import Path

import numpy as np
from pymilvus import DataType, MilvusClient

VECTOR_DIM = 512


def build_schema() -> object:
    schema = MilvusClient.create_schema(auto_id=True, enable_dynamic_field=False)
    schema.add_field("pk", DataType.INT64, is_primary=True)
    schema.add_field("employee_id", DataType.VARCHAR, max_length=32)
    schema.add_field("name", DataType.VARCHAR, max_length=128)
    schema.add_field("employee_set", DataType.VARCHAR, max_length=64)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=VECTOR_DIM)
    return schema


def create_collection(client: MilvusClient, collection_name: str) -> None:
    schema = build_schema()
    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="vector",
        index_type="FLAT",
        metric_type="COSINE",
    )
    client.create_collection(
        collection_name=collection_name,
        schema=schema,
        index_params=index_params,
    )
    print(f"Created collection '{collection_name}'")


def load_npz_rows(npz_dir: Path) -> list[dict]:
    rows = []
    npz_paths = sorted(npz_dir.glob("*.npz"))
    if not npz_paths:
        print(f"No .npz files found in {npz_dir}")
        return rows

    for npz_path in npz_paths:
        data = np.load(npz_path, allow_pickle=True)
        rows.append(
            {
                "employee_id": str(data["id"]),
                "name": str(data["name"]),
                "employee_set": str(data["EmployeeSet"]),
                "vector": data["vector"].astype(np.float32).tolist(),
            },
        )

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest employee .npz embeddings into a MilvusLite collection",
    )
    parser.add_argument(
        "--npz_dir",
        type=str,
        required=True,
        help="Directory containing .npz embedding files",
    )
    parser.add_argument(
        "--db_path",
        type=str,
        default="employees.db",
        help="Path to the MilvusLite .db file (default: employees.db)",
    )
    parser.add_argument(
        "--collection_name",
        type=str,
        default="employees",
        help="Milvus collection name (default: employees)",
    )
    parser.add_argument(
        "--drop",
        action="store_true",
        help="Drop and recreate the collection before inserting",
    )
    args = parser.parse_args()

    npz_dir = Path(args.npz_dir).resolve()
    client = MilvusClient(uri=args.db_path)
    collection_name = args.collection_name

    collection_exists = client.has_collection(collection_name)

    if args.drop:
        if collection_exists:
            client.drop_collection(collection_name)
            print(f"Dropped collection '{collection_name}'")
        create_collection(client, collection_name)
    elif not collection_exists:
        create_collection(client, collection_name)
    else:
        print(f"Collection '{collection_name}' exists — appending records")

    rows = load_npz_rows(npz_dir)
    if not rows:
        print("No rows to insert. Exiting.")
        client.close()
        return

    result = client.insert(collection_name=collection_name, data=rows)
    print(f"Inserted {result['insert_count']} records into '{collection_name}'")

    client.close()


if __name__ == "__main__":
    main()
