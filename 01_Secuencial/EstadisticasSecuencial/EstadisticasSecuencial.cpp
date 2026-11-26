#include <iostream>
#include <vector>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <iomanip>
#include <string>

using namespace std;

int main() {
    // Declaracion del arreglo en memoria y reserva previa
    vector<int> datos;
    datos.reserve(10000100);

    // Busca datos.txt en la carpeta actual o subiendo hasta 3 niveles
    vector<string> posibles_rutas = {
        "datos.txt",
        "../datos.txt",
        "../../datos.txt",
        "../../../datos.txt"
    };

    FILE* archivo = nullptr;
    string ruta_encontrada = "";

    for (const string& ruta : posibles_rutas) {
        fopen_s(&archivo, ruta.c_str(), "r");
        if (archivo != nullptr) {
            ruta_encontrada = ruta;
            break;
        }
    }

    if (!archivo) {
        cerr << "Error: No se pudo encontrar 'datos.txt' en la carpeta raiz ni en subcarpetas." << endl;
        cerr << "Asegurate de colocar 'datos.txt' dentro de la carpeta 'Estadisticas-Paralelas'." << endl;
        return 1;
    }

    cout << "Leyendo archivo desde: " << ruta_encontrada << " ..." << endl;

    // Buffer de 8 MB para acelerar la lectura desde disco
    char* buffer = new char[8 * 1024 * 1024];
    setvbuf(archivo, buffer, _IOFBF, 8 * 1024 * 1024);

    int valor;
    while (fscanf_s(archivo, "%d", &valor) == 1) {
        datos.push_back(valor);
    }

    fclose(archivo);
    delete[] buffer;

    size_t N = datos.size();
    if (N == 0) {
        cerr << "El archivo esta vacio." << endl;
        return 1;
    }
    cout << "Lectura completada. Total de elementos leidos: " << N << endl;
    cout << "Iniciando procesamiento secuencial..." << endl;

    // =========================================================================
    // INICIO DE MEDICION DE TIEMPO (SOLO PROCESAMIENTO)
    // =========================================================================
    auto inicio = chrono::high_resolution_clock::now();

    // 1. Suma, Minimo, Maximo, Suma de inversos (Armonica) y Suma de logaritmos (Geometrica)
    double suma = 0.0;
    int minimo = datos[0];
    int maximo = datos[0];
    double suma_inversos = 0.0;
    double suma_logaritmos = 0.0;
    bool contiene_cero = false;

    for (size_t i = 0; i < N; ++i) {
        int x = datos[i];
        suma += x;

        if (x < minimo) minimo = x;
        if (x > maximo) maximo = x;

        if (x == 0) {
            contiene_cero = true;
        }
        else {
            suma_inversos += 1.0 / static_cast<double>(x);
            suma_logaritmos += log(static_cast<double>(x));
        }
    }

    // 2. Media (Promedio)
    double media = suma / static_cast<double>(N);

    // 3. Varianza y Desviacion Estandar (Poblacional)
    double suma_diferencias_cuadrado = 0.0;
    for (size_t i = 0; i < N; ++i) {
        double diff = static_cast<double>(datos[i]) - media;
        suma_diferencias_cuadrado += diff * diff;
    }
    double varianza = suma_diferencias_cuadrado / static_cast<double>(N);
    double desviacion_estandar = sqrt(varianza);

    // 4. Coeficiente de Variacion (en porcentaje)
    double coef_variacion = (desviacion_estandar / media) * 100.0;

    // 5. Media Armonica y Media Geometrica
    double media_armonica = contiene_cero ? 0.0 : (static_cast<double>(N) / suma_inversos);
    double media_geometrica = contiene_cero ? 0.0 : exp(suma_logaritmos / static_cast<double>(N));

    // 6. Ordenamiento para Mediana y Moda(s)
    // Ordenamos el arreglo para encontrar la mediana y contar frecuencias sin usar memoria extra excesiva
    sort(datos.begin(), datos.end());

    // Mediana
    double mediana = 0.0;
    if (N % 2 == 0) {
        mediana = (static_cast<double>(datos[N / 2 - 1]) + static_cast<double>(datos[N / 2])) / 2.0;
    }
    else {
        mediana = static_cast<double>(datos[N / 2]);
    }

    // Moda o Modas
    int max_frecuencia = 1;
    int frecuencia_actual = 1;
    vector<int> modas;
    modas.push_back(datos[0]);

    for (size_t i = 1; i < N; ++i) {
        if (datos[i] == datos[i - 1]) {
            frecuencia_actual++;
        }
        else {
            frecuencia_actual = 1;
        }

        if (frecuencia_actual > max_frecuencia) {
            max_frecuencia = frecuencia_actual;
            modas.clear();
            modas.push_back(datos[i]);
        }
        else if (frecuencia_actual == max_frecuencia) {
            modas.push_back(datos[i]);
        }
    }

    auto fin = chrono::high_resolution_clock::now();
    // =========================================================================
    // FIN DE MEDICION DE TIEMPO
    // =========================================================================

    chrono::duration<double> duracion = fin - inicio;

    // Impresion de resultados (fuera del tiempo medido)
    cout << fixed << setprecision(4);
    cout << "\n================ RESULTADOS (SECUENCIAL) ================" << endl;
    cout << "Cantidad de datos (N):   " << N << endl;
    cout << "Media (Promedio):        " << media << endl;
    cout << "Mediana:                 " << mediana << endl;
    cout << "Moda(s) (frec = " << max_frecuencia << "):      ";
    if (modas.size() > 15) {
        cout << "Existen " << modas.size() << " modas. Primeras 15: ";
        for (size_t i = 0; i < 15; ++i) cout << modas[i] << " ";
    }
    else {
        for (size_t i = 0; i < modas.size(); ++i) cout << modas[i] << " ";
    }
    cout << endl;
    cout << "Desviacion estandar:     " << desviacion_estandar << endl;
    cout << "Varianza:                " << varianza << endl;
    cout << "Valor maximo:            " << maximo << endl;
    cout << "Valor minimo:            " << minimo << endl;
    cout << "Coeficiente de variacion:" << coef_variacion << " %" << endl;
    if (contiene_cero) {
        cout << "Media armonica:          Indefinida (el arreglo contiene 0)" << endl;
        cout << "Media geometrica:        0.0000 (el arreglo contiene 0)" << endl;
    }
    else {
        cout << "Media armonica:          " << media_armonica << endl;
        cout << "Media geometrica:        " << media_geometrica << endl;
    }
    cout << "---------------------------------------------------------" << endl;
    cout << setprecision(6);
    cout << "Tiempo de procesamiento: " << duracion.count() << " segundos" << endl;
    cout << "=========================================================" << endl;

    return 0;
}