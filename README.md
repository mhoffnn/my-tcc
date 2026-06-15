# Ferramenta para verificar se textos dissertativos argumentativos foram redigidos por IAs

Projeto que gera redações do ENEM usando diferentes modelos de IA.

## Como gerar redações com modelos de IA

1. Instale o Python e o Poetry se não tiver:

```bash
asdf install
```

2. Instala as dependências:

```bash
poetry install
```

3. Configura a chave da API do OpenRouter:

```bash
export OPENROUTER_API_KEY="<your-api-key>"
```

4. Executa o script pelo comando:

```bash
poetry run python src/generate_ai_essays.py
```

## Personalizando

```python
18   AI_MODELS = []                  # contém os modelos que você quer usar
28   AI_MODEL_NAMES = []             # contém os nomes amigáveis dos modelos
32   model_index = index // 1000     # define quantas redações serão geradas por modelo
```

Pronto! O script vai processar as redações e salvar os resultados em `database/ai_essays.csv`. Se você interromper com Ctrl+C, ele continua de onde parou na próxima execução.

## Como treinar o modelo com as redações para identificar a origem do texto

Se já tiver executado os passos 1 e 2 pode seguir, caso contrário, execute-os.

3. Execute o comando:

```bash
poetry run python src/detect_essay_autor.py
```

4. Para ter uma melhor avaliação dos resultado, execute o comando:

```bash
poetry run python src/analysis_results.py
```

Pronto! Você treinou um modelo utilizando as redações dos arquivos `database/extended_essay-br.csv` e `database/ai_essays.csv`. Os resultados estão salvos na pasta `output/`.

Para testar o modelo de forma visual, basta executar:

```bash
poetry run streamlit run src/frontend_tool.py
```

Base de dados de redações do Enem com seus respectivos temas extraídos do trabalho:

> MARINHO, J. C.; ANCHIÊTA, R. T.; MOURA, R. S. Essay-BR: a Brazilian Corpus to Automatic Essay Scoring Task. Journal of Information and Data Management, v. 13, n. 1, 15 ago. 2022.
> https://github.com/lplnufpi/essay-br
