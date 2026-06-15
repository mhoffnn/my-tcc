import pandas as pd
import time
import os
from datetime import datetime
from generate_ai_essays import (
    AI_ESSAY_FILE_PATH,
    ESSAY_FILE_PATH,
    build_prompt_from_index,
    request_openrouter,
)

NEW_MODEL_ID = "openai/gpt-oss-20b:free"
NEW_MODEL_NAME = "gpt-oss:free"


def get_llama_essays() -> pd.DataFrame:
    if not os.path.exists(AI_ESSAY_FILE_PATH):
        print(f"ERRO: Arquivo {AI_ESSAY_FILE_PATH} não encontrado")
        return pd.DataFrame()

    try:
        df = pd.read_csv(AI_ESSAY_FILE_PATH)

        llama_essays = df[df["IA"] == "llama"].copy()

        print(f"Encontrados {len(llama_essays)} registros com modelo 'llama'")
        return llama_essays

    except Exception as e:
        print(f"ERRO ao ler arquivo CSV: {e}")
        return pd.DataFrame()


def update_result(
    index: int,
    generated_text: str,
    ai_model_name: str,
    time_taken: float,
) -> None:
    df = pd.read_csv(AI_ESSAY_FILE_PATH)

    essays_df = pd.read_csv(ESSAY_FILE_PATH)
    row = essays_df.iloc[index]

    updated_row = {
        "ID": index,
        "prompt": row["prompt"],
        "essay": generated_text,
        "c1": row["c1"],
        "c2": row["c2"],
        "c3": row["c3"],
        "c4": row["c4"],
        "c5": row["c5"],
        "score": row["score"],
        "IA": ai_model_name,
        "time_taken": time_taken if time_taken is not None else "",
        "date_execution": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    mask = (df["ID"] == index) & (df["IA"] == "llama")
    if mask.any():
        for col, value in updated_row.items():
            df.loc[mask, col] = value
    else:
        mask_id = df["ID"] == index
        if mask_id.any():
            for col, value in updated_row.items():
                df.loc[mask_id, col] = value
        else:
            new_df = pd.DataFrame([updated_row])
            df = pd.concat([df, new_df], ignore_index=True)

    df.to_csv(AI_ESSAY_FILE_PATH, index=False)


def reexecute_essay(row: pd.Series, api_key: str) -> None:
    index = int(row["ID"])
    prompt_id = row["prompt"]

    print(f"\nReexecutando ID {index} (prompt {prompt_id})...")

    prompt_data = build_prompt_from_index(index)

    if prompt_data is None:
        error_msg = f"ERRO: Não foi possível reconstruir o prompt para ID {index}"
        print(error_msg)
        raise ValueError(error_msg)

    iteration_start_time = time.time()

    generated_text = request_openrouter(
        prompt_data["prompt_text"], NEW_MODEL_ID, api_key
    )

    iteration_time = time.time() - iteration_start_time

    update_result(
        index,
        generated_text,
        NEW_MODEL_NAME,
        iteration_time,
    )

    print(f"✓ ID {index} concluído em {iteration_time:.1f}s (registro sobrescrito)")


def main():
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("ERRO: OPENROUTER_API_KEY não encontrada")
        print("Por favor, defina a variável de ambiente OPENROUTER_API_KEY")
        return

    llama_essays = get_llama_essays()

    if len(llama_essays) == 0:
        print("Nenhum registro encontrado com modelo 'llama'")
        return

    print(f"\nIniciando reexecução de {len(llama_essays)} ensaios...")
    print("Modelo original: llama")
    print(f"Novo modelo: {NEW_MODEL_NAME} ({NEW_MODEL_ID})")

    try:
        for idx, row in llama_essays.iterrows():
            reexecute_essay(row, api_key)

            time.sleep(2)

        print(f"\n{'=' * 60}")
        print(f"Concluído! Total de ensaios reexecutados: {len(llama_essays)}")
        print(f"{'=' * 60}")

    except KeyboardInterrupt:
        print("\n\nInterrompido pelo usuário")
        print("Os resultados já processados foram salvos")
        raise SystemExit(0)

    except Exception as e:
        print(f"\n{'=' * 60}")
        print(f"ERRO FATAL: {e}")
        print(f"{'=' * 60}")
        print("A execução foi interrompida.")
        print("O registro que estava sendo processado NÃO foi alterado.")
        raise


if __name__ == "__main__":
    main()
