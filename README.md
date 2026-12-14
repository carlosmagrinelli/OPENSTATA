# openstata

[![CI](https://github.com/carlosmagrinelli/OPENSTATA/actions/workflows/ci.yml/badge.svg)](https://github.com/carlosmagrinelli/OPENSTATA/actions/workflows/ci.yml)

**openstata** é uma biblioteca Python open source para estatística descritiva, análise de risco e avaliação de carteiras com séries financeiras. O projeto existe para tornar os cálculos comuns de mercado **transparentes, reproduzíveis e fáceis de auditar** — sem sinais de trading opacos e sem promessas de retorno.

Ele é voltado para estudantes, pesquisadores, analistas e desenvolvedores que precisam de blocos estatísticos pequenos e combináveis para explorar dados de preços e retornos.

> Este software é educacional e analítico. Não é recomendação de investimento, sistema de trading, serviço de dados ou garantia de resultados futuros.

## O que o projeto cobre

- **Transformação de dados:** retornos simples, retornos logarítmicos e índice de riqueza acumulada.
- **Estatística descritiva:** média, desvio padrão, quantis e extremos.
- **Risco:** volatilidade anualizada, volatilidade móvel, VaR histórico, downside risk e maximum drawdown.
- **Desempenho:** retorno anualizado, Sharpe ratio e Sortino ratio.
- **Carteiras:** retorno de carteira com pesos estáticos, correlação e resumo de risco/retorno.
- **Automação:** uma CLI simples para analisar uma coluna de preços ou retornos em CSV.

## Instalação

```bash
python -m pip install openstata
```

Para desenvolvimento:

```bash
git clone https://github.com/carlosmagrinelli/OPENSTATA.git
cd OPENSTATA
python -m pip install -e '.[dev]'
python -m pytest
```

## Exemplo rápido

```python
import pandas as pd
from openstata import (
    max_drawdown,
    portfolio_statistics,
    returns,
    sharpe_ratio,
    volatility,
)

prices = pd.Series([100, 102, 101, 105, 103])
period_returns = returns(prices)

print("volatilidade:", volatility(period_returns))
print("Sharpe:", sharpe_ratio(period_returns))
print("drawdown:", max_drawdown(prices))

asset_returns = pd.DataFrame({
    "ETF_A": [0.01, -0.02, 0.015, 0.0],
    "ETF_B": [0.005, -0.01, 0.01, 0.002],
})
print(portfolio_statistics(asset_returns, {"ETF_A": 0.6, "ETF_B": 0.4}, periods_per_year=252))
```

## Linha de comando

Dado um CSV com uma coluna `close` de preços:

```bash
openstata prices.csv --column close --returns
```

A CLI imprime estatística descritiva, volatilidade anualizada, Sharpe, VaR histórico de 95% e maximum drawdown.

## Convenções estatísticas

- Retorno simples: `P_t / P_(t-1) - 1`.
- Retorno logarítmico: `log(P_t) - log(P_(t-1))`.
- Volatilidade: desvio padrão amostral anualizado por `sqrt(periods_per_year)`.
- Sharpe: excesso de retorno sobre uma taxa livre de risco anual constante.
- VaR histórico: quantil empírico convertido em um limiar de perda positivo.
- Maximum drawdown: pior perda percentual entre um pico e o vale seguinte.
- Pesos de carteira: devem ser nomeados e somar exatamente 1.0; pesos negativos são aceitos para representar posições vendidas.

As convenções ficam explícitas no código e nos testes para que sejam revisadas antes de qualquer uso em produção.

## O que o openstata não faz

O pacote não baixa cotações, não valida a qualidade da fonte de dados, não prevê preços, não executa ordens e não substitui revisão estatística ou controles de risco. O usuário é responsável por frequência, moeda, ajustes corporativos, custos, sobrevivorship bias e demais hipóteses da análise.

## Roadmap

- [ ] Intervalos de confiança e testes de hipótese para retornos.
- [ ] VaR paramétrico e Expected Shortfall.
- [ ] Rebalanceamento e custos de transação em simulações.
- [ ] Relatórios HTML reproduzíveis.
- [ ] Documentação com exemplos reais e datasets fornecidos pelos usuários.

## Contribuição

Contribuições são bem-vindas. Cada nova métrica deve documentar sua convenção estatística e incluir testes para casos normais e entradas inválidas. Execute `python -m pytest` antes de abrir um pull request. Consulte [CONTRIBUTING.md](CONTRIBUTING.md).

## Licença

MIT. Consulte [LICENSE](LICENSE).
