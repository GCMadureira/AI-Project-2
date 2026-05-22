import React, { useState } from 'react';
import { View, Text, TextInput, TouchableOpacity, Image, StyleSheet, 
         FlatList, ActivityIndicator, KeyboardAvoidingView, Platform
} from 'react-native';

export default function App() {
  const [ingredients, setIngredients] = useState([]);
  const [newIngredient, setNewIngredient] = useState('');
  const [resultMode, setResultMode] = useState(false); 
  const [testMode, setTestMode] = useState(false);
  const [algoritmo, setAlgoritmo] = useState(1);
  const [imagem, setImagem] = useState(0);
  const [result, setResult] = useState(0);
  const [loading, setLoading] = useState(false);
  const [ratio, setRatio] = useState(0);

  const [seed, setSeed] = useState('');
  const [testSize, setTestSize] = useState(0.3);
  const [meanError, setMeanError] = useState(0);
  const [meanSquaredError, setMeanSquaredError] = useState(0);
  const [medianError, setMedianError] = useState(0);
  const [rSquared, setRSquared] = useState(0);

  const handleAddIngredient = () => {
    if(resultMode){
      setResultMode(false)
      setTestMode(false)
    }
    else{
      if (newIngredient.trim().length > 0) {
        const newElem = [newIngredient.trim(),1]

        let flag = false
        for(let elem of ingredients){
          if(elem[0] === newElem[0]){
            elem[1]++
            flag = true
          }
        }

        if(!flag){
          setIngredients([...ingredients, newElem])
        }

        setNewIngredient('');
      }
    }
  }

  const handleQuantityUpdate = (index, step) => {
    setIngredients(ingredients.map((elemento, indice) => {
      if(indice === index){
        return [elemento[0], Math.max(elemento[1] + step,1)]
      }
      return elemento
    }))
  }

  // Função para remover uma string
  const handleRemoveIngredient = (index) => {
    const updatedIngredients = ingredients.filter((_, i) => i !== index);
    setIngredients(updatedIngredients);
  };

  const handleCalculateProbability = () => {
    if (ingredients.length === 0) return;

    setResultMode(true)
    setTestMode(false)

    const algs = ["linear", "forest", "gradient", "knn"]
    const alg = algs[algoritmo - 1]
    
    fetch("http://localhost:8000/query", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          ingredientList: ingredients,
          algoritmo: alg,
        })
    })
    .then((response) => response.json())
    .then((response) => {
      setResult(response["predictedValue"])

      const URL = `data:image/png;base64,${response["grafico"]}`

      setImagem({ uri: URL} )

      Image.getSize(
        URL,
        (width, height) => {
          setRatio(width / height);
        },
        (error) => {
          console.log("Houve um erro a dar parse a uma imagem");
        }
      )
    });
  };

  const handleTest = () => {
    setResultMode(true)
    setTestMode(true)

    const algs = ["linear", "forest", "gradient", "knn"]
    const alg = algs[algoritmo - 1]

    const parsedTestSize = parseFloat(Math.min(Math.max(testSize, 0.0), 0.9) )
    const parsedSeed = seed === '' ? NaN : parseInt(seed%4294967295)

    fetch("http://localhost:8000/test", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          testSize: isNaN(parsedTestSize) ? null : parsedTestSize,
          algoritmo: alg,
          seed: isNaN(parsedSeed) ? null : parsedSeed,
        })
    })
    .then((response) => response.json())
    .then((response) => {
      setSeed(response["seed"])
      setMeanError(response["meanError"])
      setMeanSquaredError(response["meanSquaredError"])
      setMedianError(response["medianError"])
      setRSquared(response["rSquared"])

      const URL = `data:image/png;base64,${response["grafico"]}`

      setImagem({ uri: URL} )

      Image.getSize(
        URL,
        (width, height) => {
          setRatio(width / height);
        },
        (error) => {
          console.log("Houve um erro a dar parse a uma imagem");
        }
      )
    });
  };

  return (
    <KeyboardAvoidingView 
      style={styles.container} 
      behavior={Platform.OS === 'ios' ? 'padding' : 'height'}
    >
      {/* HEADER COM IMAGEM DO MCDONALDS */}
      <View style={styles.header}>
        <Text style={styles.headerTitle}>Mc</Text>
        <Image
          style={styles.MiddleImage}
          source={require('../assets/images/WacDonaredu.png')}
        />
        <Text style={styles.headerTitle}>Predictor</Text>
      </View>

      {/* IMAGEM ILUSTRATIVA DO HAMBÚRGUER */}
      <Image 
        source={require('../assets/images/hamburgar.jpg')} 
        style={styles.burgerImage} 
      />

      {/* SISTEMA DE ADICIONAR STRINGS */}
      {resultMode ? (
        <View style={[styles.inputContainer,{justifyContent : 'center'}]}>
          <TouchableOpacity style={[{paddingVertical : 15},styles.addButton]} onPress={handleAddIngredient}>
            <Text style={styles.addButtonText}>Voltar</Text>
          </TouchableOpacity>
        </View>
      ) : (
        <View style={styles.inputContainer}>
          <TextInput
            style={styles.input}
            placeholder="Ex: Queijo Cheddar, Bacon, Pickles..."
            value={newIngredient}
            onChangeText={setNewIngredient}
            placeholderTextColor="#999"
          />
          <TouchableOpacity style={styles.addButton} onPress={handleAddIngredient}>
            <Text style={styles.addButtonText}>Adicionar Ingrediente</Text>
          </TouchableOpacity>
        </View>
      )}
      
      { !resultMode ? (
      <View style={{ flex: 1 }}>
        {/* LISTA DE INGREDIENTES */}
        <View style={styles.listContainer}>
          <Text style={styles.listTitle}>Ingredientes:</Text>
          <FlatList
            data={ingredients}
            keyExtractor={(item, index) => index.toString()}
            renderItem={({ item, index }) => (
              <View style={styles.ingredientItem}>
                <View>
                  <Text style={styles.ingredientText}>{item[0]} - {item[1]}</Text>
                </View>
                <View style={{flexDirection : 'row', gap : 10}}>
                  <TouchableOpacity onPress={() => handleRemoveIngredient(index)}>
                    <Text style={styles.removeText}>x</Text>
                  </TouchableOpacity>
                  <TouchableOpacity onPress={() => handleQuantityUpdate(index, 1)}>
                    <Text style={styles.removeText}>+</Text>
                  </TouchableOpacity>
                  <TouchableOpacity onPress={() => handleQuantityUpdate(index, -1)}>
                    <Text style={styles.removeText}>-</Text>
                  </TouchableOpacity>
                </View>
              </View>
            )}
            ListEmptyComponent={<Text style={styles.emptyText}>Começa a adicionar ingredientes!</Text>}
          />
        </View>

        {/* ÁREA DO MODELO PREDITIVO DE IA */}
        <View style={styles.aiContainer}>
          {loading ? (
            <ActivityIndicator size="large" color="#DA291C" />
          ) : ( 
            <>
              <TouchableOpacity
                style={[algoritmo === 1 && styles.algorithm_slider]}
                onPress={() => setAlgoritmo(1)}
              >
                  <Text>Regressão Linear</Text>
              </TouchableOpacity>
              <TouchableOpacity
                style={[algoritmo === 2 && styles.algorithm_slider]}
                onPress={() => setAlgoritmo(2)}
              >
                  <Text>Random Forest</Text>
              </TouchableOpacity>
              <TouchableOpacity
                style={[algoritmo === 3 && styles.algorithm_slider]}
                onPress={() => setAlgoritmo(3)}
              >
                  <Text>Gradient Boosting</Text>
              </TouchableOpacity>
              <TouchableOpacity
                style={[algoritmo === 4 && styles.algorithm_slider]}
                onPress={() => setAlgoritmo(4)}
              >
                  <Text>KNN</Text>
              </TouchableOpacity>
              <TouchableOpacity 
                style={styles.predictButton} 
                onPress={handleCalculateProbability}
              >
                <Text style={styles.predictButtonText}>Calcular Revenue Esperada</Text>
              </TouchableOpacity>

              <TouchableOpacity 
                style={styles.predictButton} 
                onPress={handleTest}
              >
                <Text style={styles.predictButtonText}>Testar Modelo</Text>
              </TouchableOpacity>
              <View style={styles.testConfigContainer}>
                  <View style={styles.testInputBlock}>
                    <Text>Seed</Text>

                    <TextInput
                      style={styles.testInput}
                      placeholder="Aleatória"
                      value={seed}
                      onChangeText={setSeed}
                      keyboardType="numeric"
                    />
                  </View>

                  <View style={styles.testInputBlock}>
                    <Text>Porção de Teste</Text>

                    <TextInput
                      style={styles.testInput}
                      value={String(testSize)}
                      onChangeText={(text) => setTestSize(text)}
                      keyboardType="numeric"
                    />
                  </View>
              </View>
            </>
          )}
        </View>
      </View> 
      ) : (
       <View 
          style={{ flex: 1 }} 
          onLayout={(e) => setAltura(e.nativeEvent.layout.height)}
        >
        <View style={{ 
              flex: 1, 
              alignItems: 'center', 
              justifyContent: 'center', 
              marginVertical: 20,
              flexDirection: 'row',
              gap: 15,
              flexWrap: 'wrap',
        }}>
          {imagem !== 0 &&(
            <Image 
              source={imagem}
              resizeMode="contain"
              style={{ 
                height: '100%',
                maxWidth: '75%',
                aspectRatio: ratio,
              }}
            />
          )}
          <View style={{justifyContent:'center', alignItems:'center'}}>
            { !testMode ? (
              <Text>
                Revenue esperada: {result.toFixed(2) + '\u20AC'}
              </Text>
            ) : (
              <>
                <Text>Erro Médio Absoluto: {meanError.toFixed(2) + '\u20AC'}</Text>
                <Text>Erro Quadrado Médio: {meanSquaredError.toFixed(2) + '\u20AC'}</Text>
                <Text>Erro Mediano Absoluto: {medianError.toFixed(2) + '\u20AC'}</Text>
                <Text>Valor do R^2: {rSquared.toFixed(2)}</Text>
                <Text>Seed Usada: {seed}</Text>
                <Text>Percentagem do Dataset Usada para Teste: {Math.min(Math.max(testSize, 0.0), 0.9) * 100}%</Text>
              </>
            )}
          </View>
        </View>
      </View>
    )}
    </KeyboardAvoidingView>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#F9F9F9',
  },
  header: {
    backgroundColor: '#DA291C', 
    paddingTop: 20,
    paddingBottom: 20,
    alignItems: 'center',
    flexDirection: 'row',
    justifyContent: 'center',
    elevation: 5,
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.2,
    shadowRadius: 2,
    gap: 20,
  },
  MiddleImage : {
    width : 60,
    height: 60,
    resizeMode : 'contain',
  },
  logo: {
    width: 40,
    height: 40,
    marginRight: 10,
  },
  headerTitle: {
    color: '#FFFFFF', // Amarelo McDonald's
    fontSize: 24,
    fontWeight: 'bold',
  },
  burgerImage: {
    width: '100%',
    height: 200,
  },
  inputContainer: {
    flexDirection: 'row',
    padding: 15,
    backgroundColor: '#FFF',
    borderBottomWidth: 1,
    borderColor: '#E0E0E0',
  },
  input: {
    flex: 1,
    height: 45,
    borderWidth: 1,
    borderColor: '#CCC',
    borderRadius: 8,
    paddingHorizontal: 15,
    fontSize: 16,
    backgroundColor: '#FFF',
  },
  addButton: {
    backgroundColor: '#FFC72C',
    justifyContent: 'center',
    alignItems: 'center',
    paddingHorizontal: 20,
    borderRadius: 8,
    marginLeft: 10,
  },
  addButtonText: {
    color: '#333',
    fontWeight: 'bold',
    fontSize: 16,
  },
  listContainer: {
    flex: 1,
    padding: 15,
  },
  listTitle: {
    fontSize: 18,
    fontWeight: 'bold',
    marginBottom: 10,
    color: '#333',
  },
  ingredientItem: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    backgroundColor: '#FFF',
    padding: 15,
    borderRadius: 8,
    marginBottom: 8,
    borderWidth: 1,
    borderColor: '#EEE',
  },
  ingredientText: {
    fontSize: 16,
    color: '#333',
  },
  removeText: {
    color: '#DA291C',
    fontWeight: 'bold',
    fontSize: 16,
  },
  emptyText: {
    textAlign: 'center',
    color: '#999',
    marginTop: 20,
    fontStyle: 'italic',
  },
  aiContainer: {
    padding: 20,
    backgroundColor: '#FFF',
    borderTopWidth: 1,
    borderColor: '#EEE',
    minHeight: 120,
    justifyContent: 'center',
    alignItems: 'center',
    flexDirection: 'row',
    gap : 30,
  },
  algorithm_slider : {
    borderColor : 'black',
    borderRadius: 15,
    borderWidth : 0.5,
    padding     : 20  
  },
  predictButton: {
    backgroundColor: '#DA291C',
    padding: 15,
    borderRadius: 8,
    alignItems: 'center',
  },
  predictButtonText: {
    color: '#FFF',
    fontSize: 18,
    fontWeight: 'bold',
  },
  resultBox: {
    alignItems: 'center',
  },
  resultLabel: {
    fontSize: 16,
    color: '#555',
  },
  resultValue: {
    fontSize: 42,
    fontWeight: '900',
    color: '#27AE60', 
    marginVertical: 5,
  },
  resultSubtext: {
    fontSize: 14,
    color: '#777',
    fontStyle: 'italic',
  },
  testConfigContainer: {
    padding: 15,
    borderWidth: 1,
    borderColor: '#DDD',
    borderRadius: 10,
    backgroundColor: '#FAFAFA',
    flexDirection: 'row',
    gap: 15,
  },
  testConfigTitle: {
    fontSize: 16,
    fontWeight: 'bold',
    marginBottom: 10,
  },
  testInputBlock: {
    flex: 1,
  },
  testInput: {
    borderWidth: 1,
    borderColor: '#CCC',
    borderRadius: 8,
    paddingHorizontal: 10,
    paddingVertical: 8,
    marginTop: 5,
    backgroundColor: '#FFF',
  },
});
