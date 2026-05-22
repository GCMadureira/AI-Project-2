# MC Predictor

Trabalho realizado no âmbito da cadeira "Inteligência Artificial" do terceiro ano da LEIC na FEUP por:

* Daniel Duarte (up202306000@up.pt)
* Gustavo Madureira (up202304978@up.pt)

### Como correr

Para correr a aplicação, é necessário ter npm (Node Package Manager) para javascript instalado, assim como python. De seguida, basta correr estes comandos para instalar as dependências necessárias:

```bash
$ npm install
$ pip install -r requirements.txt # com um ambiente virtual ou outro package manager qualquer, como conda e micromamba
```

Por fim, para correr a aplicação, basta usar o seguinte comando:

```bash
$ npm run dev

# ou, se necessário, para correr os dois servidores em separado
$ npx expo start
$ uvicorn backend.server:app --reload --host 0.0.0.0 --port 8000
```

### Instruções de Uso

O MC Predictor tem como objetivo ajudar no design de novos hamburgueres do McDonalds, via previsões do possível lucro gerado por estes através de modelos de inteligência artificial. Estão presentes atualmente 4 modelos diferentes, baseados nos seguintes algoritmos de regressão: Regressão Linear, Random Forest, Gradient Boosting e K-Nearest Neighbours. Assim, a interface disponibiliza dois modos de uso:

* Modo de Previsão: neste modo, o utilizador pode adicionar os ingredientes que compõem o hamburger, escolher um dos modelos disponibilizados, e carregar no botão "Calcular Revenue Esperada". De seguida, deverá aparecer uma imagem com detalhes sobre a previsão feita (importância de cada ingrediente, relação a hamburgueres existentes), assim como o valor em euros do lucro esperado.

* Modo de Teste: este modo serve para testar a performance de cada modelo para o problema em mão. É possível dar como input a porção do dataset que será usada para testar, assim como a seed que será usada para dividir o dataset em treino/teste. A mesma imagem que a do primeiro modo será apresentada, mas desta vez com diferentes estatísticas sobre a performance do modelo. 
