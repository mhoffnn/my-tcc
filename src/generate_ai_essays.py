import pandas as pd
import json
from datetime import datetime
import time
import os
import requests
from typing import Optional, Dict, Any, Tuple

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATABASE_DIR = os.path.join(BASE_DIR, "database")

ESSAY_FILE_PATH = os.path.join(DATABASE_DIR, "extended_essay-br.csv")
PROMPTS_FILE_PATH = os.path.join(DATABASE_DIR, "prompts.csv")
AI_ESSAY_FILE_PATH = os.path.join(DATABASE_DIR, "ai_essays.csv")

os.makedirs(os.path.dirname(AI_ESSAY_FILE_PATH), exist_ok=True)

AI_MODELS = [
    "deepseek/deepseek-chat-v3.1:free",
    "openai/gpt-4o-mini",
    "qwen/qwen-3-30b-a3b:free",
    "google/gemini-2.5-flash-lite",
    "meta-llama/llama-4-maverick:free",
    "mistralai/vixtral-small-24b-2507"
    "openai/gpt-oss-20b:free",
]

AI_MODEL_NAMES = [
    "deepseek:free", 
    "gtp-mini", 
    "qwen:free", 
    "gemini", 
    "llama:free", 
    "mistral"
    "gpt-oss:free", 
]

def get_ai_model_by_index(index: int) -> Tuple[str, str]:
    model_index = index // 1000
    if model_index < len(AI_MODELS):
        return AI_MODELS[model_index], AI_MODEL_NAMES[model_index]
    return AI_MODELS[-1], AI_MODEL_NAMES[-1]


def get_current_index() -> int:
    if os.path.exists(AI_ESSAY_FILE_PATH):
        try:
            df = pd.read_csv(AI_ESSAY_FILE_PATH)
            if len(df) > 0 and "ID" in df.columns:
                processed = df[
                    df["ia_essay"].notna() & 
                    (df["ia_essay"] != "") & 
                    (~df["ia_essay"].str.startswith("ERRO:", na=False))
                ]
                if len(processed) > 0:
                    current_index = int(processed["ID"].max()) + 1
                else:
                    current_index = 0
            else:
                current_index = 0
        except (pd.errors.EmptyDataError, FileNotFoundError):
            current_index = 0
    else:
        current_index = 0
    
    if current_index == 0 and not os.path.exists(AI_ESSAY_FILE_PATH):
        initialize_output_file()
    
    return current_index


def initialize_output_file():
    columns = ["ID", "prompt", "title", "ia_essay", "c1", "c2", "c3", "c4", "c5", 
               "score", "IA", "time_taken", "date_execution"]
    pd.DataFrame(columns=columns).to_csv(AI_ESSAY_FILE_PATH, index=False)


def build_prompt_from_index(index: int) -> Optional[Dict[str, Any]]:
    essays_df = pd.read_csv(ESSAY_FILE_PATH)
    prompts_df = pd.read_csv(PROMPTS_FILE_PATH)
    
    if index >= len(essays_df):
        return None
    
    row = essays_df.iloc[index]
    prompt_id = row["prompt"]
    score = row["score"]
    c1, c2, c3, c4, c5 = row["c1"], row["c2"], row["c3"], row["c4"], row["c5"]
    
    prompt_match = prompts_df.loc[prompts_df["id"] == prompt_id, ["title", "description"]]
    
    if len(prompt_match) == 0:
        return None
    
    prompt_title = prompt_match.iloc[0]["title"]
    prompt_description = prompt_match.iloc[0]["description"]
    
    prompt_text = f"""Você é um especialista em redação do ENEM. Escreva uma redação dissertativa-argumentativa sobre o tema:

TEMA: {prompt_title}

CONTEXTO E DESCRIÇÃO:
{prompt_description}

INSTRUÇÕES ESPECÍFICAS:
1. A redação deve ter ENTRE 20 E 30 LINHAS (não mais, não menos)
2. Deve ser uma dissertação argumentativa no padrão ENEM
3. Deve apresentar uma tese clara, argumentos bem desenvolvidos e uma proposta de intervenção
4. Deve respeitar a estrutura: introdução, desenvolvimento e conclusão
5. NÃO inclua título
6. NÃO inclua metadados ou explicações adicionais
7. Retorne APENAS o texto da redação, sem comentários ou formatação extra

CRITÉRIOS DE AVALIAÇÃO (alvo de pontuação: {score}):
- Competência 1 (C1): {c1} pontos - Demonstrar domínio da modalidade escrita formal
- Competência 2 (C2): {c2} pontos - Compreender a proposta de redação e aplicar conceitos de várias áreas
- Competência 3 (C3): {c3} pontos - Selecionar, relacionar, organizar e interpretar informações
- Competência 4 (C4): {c4} pontos - Demonstrar conhecimento dos mecanismos linguísticos
- Competência 5 (C5): {c5} pontos - Elaborar proposta de intervenção para o problema abordado

IMPORTANTE: Retorne APENAS o texto da redação, sem nenhum texto adicional antes ou depois."""
    
    return {
        "index": index,
        "prompt_id": prompt_id,
        "prompt_title": prompt_title,
        "prompt_description": prompt_description,
        "prompt_text": prompt_text,
        "score": score,
        "c1": c1,
        "c2": c2,
        "c3": c3,
        "c4": c4,
        "c5": c5
    }


def format_essay_text(text: str) -> str:
    text = text.replace('\n', ' ').replace('\r', ' ')
    text = ' '.join(text.split())
    return text.strip()


def request_openrouter(prompt_text: str, model_id: str, api_key: str) -> str:
    url = "https://openrouter.ai/api/v1/chat/completions"
    
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/mhoffnn/tcc",
        "X-Title": "ENEM Essay Generator"
    }
    
    payload = json.dumps({
        "model": model_id,
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": prompt_text}]
            }
        ]
    })
    
    try:
        response = requests.post(url, data=payload, headers=headers)
        response.raise_for_status()
        
        result = response.json()
        generated_text = result["choices"][0]["message"]["content"].strip()
        return format_essay_text(generated_text)
        
    except requests.exceptions.RequestException as e:
        raise Exception(f"Erro na requisição OpenRouter: {str(e)}")
    except (KeyError, IndexError) as e:
        raise Exception(f"Erro ao processar resposta da API: {str(e)}")


def save_result(prompt_data: Dict[str, Any], generated_text: str, 
                ai_model_id: str, ai_model_name: str, time_taken: float):
    essays_df = pd.read_csv(ESSAY_FILE_PATH)
    index = prompt_data["index"]
    row = essays_df.iloc[index]
    
    new_row = {
        "ID": index,
        "prompt": row["prompt"],
        "title": row["title"] if "title" in row else "",
        "ia_essay": generated_text,
        "c1": row["c1"],
        "c2": row["c2"],
        "c3": row["c3"],
        "c4": row["c4"],
        "c5": row["c5"],
        "score": row["score"],
        "IA": ai_model_name,
        "time_taken": time_taken,
        "date_execution": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    
    columns = ["ID", "prompt", "title", "ia_essay", "c1", "c2", "c3", "c4", "c5", 
               "score", "IA", "time_taken", "date_execution"]
    
    if os.path.exists(AI_ESSAY_FILE_PATH):
        try:
            df = pd.read_csv(AI_ESSAY_FILE_PATH)
            if len(df) == 0:
                df = pd.DataFrame(columns=columns)
        except pd.errors.EmptyDataError:
            df = pd.DataFrame(columns=columns)
    else:
        df = pd.DataFrame(columns=columns)
    
    new_df = pd.DataFrame([new_row], columns=df.columns)
    df = pd.concat([df, new_df], ignore_index=True)
    df.to_csv(AI_ESSAY_FILE_PATH, index=False)


def main():
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("ERRO: OPENROUTER_API_KEY não encontrada")
        return
    
    current_index = get_current_index()
    essays_df = pd.read_csv(ESSAY_FILE_PATH)
    total_rows = len(essays_df)
    ai_model_id, ai_model_name = get_ai_model_by_index(current_index)
    
    print(f"Iniciando: índice {current_index} | Modelo: {ai_model_name} | Restantes: {total_rows - current_index}")
    
    try:
        while current_index < total_rows:
            prompt_data = build_prompt_from_index(current_index)
            
            if prompt_data is None:
                current_index += 1
                continue
            
            try:
                iteration_start_time = time.time()
                generated_text = request_openrouter(
                    prompt_data["prompt_text"], 
                    ai_model_id, 
                    api_key
                )
                
                iteration_time = time.time() - iteration_start_time
                
                save_result(
                    prompt_data, 
                    generated_text, 
                    ai_model_id, 
                    ai_model_name, 
                    iteration_time
                )
                
                print(f"[{current_index}/{total_rows-1}] OK ({iteration_time:.1f}s)")
                
            except Exception as e:
                print(f"[{current_index}/{total_rows-1}] Erro: {e}")
                if prompt_data is not None:
                    save_result(
                        prompt_data,
                        f"ERRO: {str(e)}",
                        ai_model_id,
                        ai_model_name,
                        None
                    )
            
            current_index += 1
            ai_model_id, ai_model_name = get_ai_model_by_index(current_index)
        
        print(f"Concluído! Total: {total_rows}")
        
    except KeyboardInterrupt:
        print("\nInterrompido pelo usuário")
        print(f"Progresso salvo. Próximo índice: {current_index}")
        print(f"Processadas: {current_index} | Restantes: {total_rows - current_index}")
        raise SystemExit(0)


if __name__ == "__main__":
    main()
