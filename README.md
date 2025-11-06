# Meu TCC

Projeto que gera redações do ENEM usando diferentes modelos de IA.

## Como rodar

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

4. Executa o script:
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



Base de dados de redações do Enem com seus respectivos temas extraídos do trabalho:
> MARINHO, J. C.; ANCHIÊTA, R. T.; MOURA, R. S. Essay-BR: a Brazilian Corpus to Automatic Essay Scoring Task. Journal of Information and Data Management, v. 13, n. 1, 15 ago. 2022.
> https://github.com/lplnufpi/essay-br
