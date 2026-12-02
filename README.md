# MCEQ 12576 – Projeto Final: permissão de uso de IA × tempo de implementação

**Equipe:** Marcelo Oliveira,
Mateus Mergulhão RA:24012785
Caiuã Soares RA: 24006976
(Engenharia de Software, PUC-Campinas, 2º sem. 2026)

## Pergunta
Em tarefas reais de manutenção e evolução de projetos open source maduros, realizadas por desenvolvedores experientes,
a permissão de uso de ferramentas de IA generativa (Cursor Pro + Claude 3.5/3.7 Sonnet) está associada a uma diferença
no tempo de implementação (minutos), comparada à proibição de uso de IA?

- H0: μ_IA = μ_semIA (médias de ln(tempo))
- H1: μ_IA ≠ μ_semIA (bilateral), α = 0,05

## Origem dos dados
- Becker, J.; Rush, N.; Barnes, E.; Rein, D. (2025). *Measuring the Impact of Early-2025 AI on Experienced Open-Source Developer Productivity*. arXiv:2507.09089.
- Dados anonimizados publicados pelos autores: https://github.com/METR/Measuring-Early-2025-AI-on-Exp-OSS-Devs
  (arquivo `data_complete.csv`, commit `7ff2d7670235f531dff77eff58355bd77392f396`, acesso em 12/11/2026).
- Cópia idêntica e dicionário de variáveis: CMU Statistics Data Repository (Reinhart, 2025), `data/metr-ai.csv`.
- Licença: o repositório dos autores não declara licença explícita; os dados foram publicados para fins de replicação
  e são usados aqui apenas para fins acadêmicos, com atribuição. Por isso este repositório **não redistribui** o CSV: o script o baixa da fonte original, na versão fixa (commit acima).

## Como reexecutar
```bash
pip install -r requirements.txt
python analise.py
```
O script:
1. baixa `dados/brutos/data_complete.csv` (se ainda não existir) da versão fixa do repositório original;
2. gera `dados/limpos/tarefas_limpas.csv` (nenhum dado bruto é editado à mão);
3. imprime e salva em `resultados.txt` a descritiva, a ANOVA em DBC, os pressupostos, o teste de permutação
   (semente `default_rng(2026)`), as análises exploratórias e a análise de sensibilidade de poder;
4. salva a figura do artigo em `figuras/figura1.png`.

## Estrutura
```
analise.py          # dados brutos -> números e figura do artigo
requirements.txt
dados/brutos/       # data_complete.csv baixado pelo script (não versionado)
dados/limpos/       # tarefas_limpas.csv gerado pelo script (não versionado)
figuras/figura1.png # gerada pelo script
resultados.txt      # saída completa do script
```
