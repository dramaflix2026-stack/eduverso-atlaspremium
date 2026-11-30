Image Studio AI — operação

69 ordens de 4 imagens = 276. Cardiovascular: ordens 4–8 (5×4); outros 8 sistemas: 8 temas × 4 imagens.
Ordens cardiovascular 6,7,8 estão bloqueadas até confirmar os temas corretos.
As quatro perspectivas são propostas iniciais, não a confirmação de especificações antigas.

Segurança: STUDIO_PASSWORD, SESSION_SECRET, OPENAI_API_KEY definidos exclusivamente no Railway. Repositório deve ser alterado para PRIVATE.
Dados: montar volume Railway em /data, configurar DATA_DIR=/data. Sem volume, SQLite e imagens não são persistentes.

Piloto: apenas imagem 001, sistema Cardiovascular, ordem 04, Artérias, vista geral. MAX_GENERATIONS_TOTAL=1, MAX_BUDGET_USD=0.05. Modelo default gpt-image-1-mini depreciado, sem fallback automático. Custos são estimativas, não a fatura real. Aprovação requer revisão anatômica humana.
