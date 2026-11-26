#include <iostream>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <string>
#include <omp.h>
#include <windows.h>

using namespace std;

void mostrarCaracteristicasEquipo(int num_nucleos, int num_hilos) {
    SYSTEM_INFO sysInfo;
    GetSystemInfo(&sysInfo);

    MEMORYSTATUSEX memInfo;
    memInfo.dwLength = sizeof(MEMORYSTATUSEX);
    GlobalMemoryStatusEx(&memInfo);
    double ram_gb = static_cast<double>(memInfo.ullTotalPhys) / (1024.0 * 1024.0 * 1024.0);

    cout << "---------------- CARACTERISTICAS DEL EQUIPO ----------------" << endl;
    cout << "Procesadores logicos detectados: " << num_nucleos << endl;
    cout << "Hilos configurados para OpenMP:  " << num_hilos << endl;
    cout << fixed << setprecision(2);
    cout << "Memoria RAM total:               " << ram_gb << " GB" << endl;
    cout << "------------------------------------------------------------" << endl;
}

int main() {
    // 1. Configuracion de hilos segun la rubrica
    int nucleos_detectados = omp_get_num_procs();
    int hilos_a_usar = (nucleos_detectados < 4) ? 4 : nucleos_detectados;
    omp_set_num_threads(hilos_a_usar);

    mostrarCaracteristicasEquipo(nucleos_detectados, hilos_a_usar);

    // 2. Lectura del archivo (fuera del tiempo de procesamiento)
    vector<int> datos;
    datos.reserve(10000100);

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
        cerr << "Error: No se pudo encontrar 'datos.txt'." << endl;
        return 1;
    }

    cout << "Leyendo archivo desde: " << ruta_encontrada << " ..." << endl;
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
    cout << "Lectura completada. Total de elementos: " << N << endl;
    cout << "Iniciando procesamiento paralelo con OpenMP (" << hilos_a_usar << " hilos)..." << endl;

    // =========================================================================
    // INICIO DE MEDICION DE TIEMPO (SOLO PROCESAMIENTO)
    // =========================================================================
    double inicio = omp_get_wtime();

    double suma = 0.0;
    int minimo = datos[0];
    int maximo = datos[0];
    double suma_inversos = 0.0;
    double suma_logaritmos = 0.0;
    int conteo_ceros = 0;

    // 1. Calculo paralelo de suma, min, max, inversos y logaritmos (compatible con MSVC OpenMP 2.0)
#pragma omp parallel reduction(+:suma, suma_inversos, suma_logaritmos, conteo_ceros)
    {
        int min_local = datos[0];
        int max_local = datos[0];

#pragma omp for schedule(static)
        for (long long i = 0; i < static_cast<long long>(N); ++i) {
            int x = datos[i];
            suma += x;

            if (x < min_local) min_local = x;
            if (x > max_local) max_local = x;

            if (x == 0) {
                conteo_ceros++;
            }
            else {
                suma_inversos += 1.0 / static_cast<double>(x);
                suma_logaritmos += log(static_cast<double>(x));
            }
        }

#pragma omp critical
        {
            if (min_local < minimo) minimo = min_local;
            if (max_local > maximo) maximo = max_local;
        }
    }

    bool contiene_cero = (conteo_ceros > 0);
    double media = suma / static_cast<double>(N);

    // 2. Calculo paralelo de la Varianza
    double suma_diferencias_cuadrado = 0.0;
#pragma omp parallel for reduction(+:suma_diferencias_cuadrado) schedule(static)
    for (long long i = 0; i < static_cast<long long>(N); ++i) {
        double diff = static_cast<double>(datos[i]) - media;
        suma_diferencias_cuadrado += diff * diff;
    }

    double varianza = suma_diferencias_cuadrado / static_cast<double>(N);
    double desviacion_estandar = sqrt(varianza);
    double coef_variacion = (desviacion_estandar / media) * 100.0;

    double media_armonica = contiene_cero ? 0.0 : (static_cast<double>(N) / suma_inversos);
    double media_geometrica = contiene_cero ? 0.0 : exp(suma_logaritmos / static_cast<double>(N));

    // 3. Histograma paralelo (Counting Sort) para Mediana y Moda(s)
    const int RANGO_MAX = 1000001;
    vector<int> histograma_global(RANGO_MAX, 0);
    vector<vector<int>> histogramas_locales(hilos_a_usar, vector<int>(RANGO_MAX, 0));

    int max_frecuencia = 0;

#pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int* hist_local = histogramas_locales[tid].data();

#pragma omp for schedule(static)
        for (long long i = 0; i < static_cast<long long>(N); ++i) {
            hist_local[datos[i]]++;
        }

        // Combinar histogramas locales en el global y buscar frecuencia maxima local
        int max_frec_local = 0;
#pragma omp for schedule(static)
        for (int v = 0; v < RANGO_MAX; ++v) {
            int total_v = 0;
            for (int t = 0; t < hilos_a_usar; ++t) {
                total_v += histogramas_locales[t][v];
            }
            histograma_global[v] = total_v;
            if (total_v > max_frec_local) {
                max_frec_local = total_v;
            }
        }

#pragma omp critical
        {
            if (max_frec_local > max_frecuencia) {
                max_frecuencia = max_frec_local;
            }
        }
    }

    // Calcular Mediana a partir del histograma global
    double mediana = 0.0;
    size_t pos1 = (N % 2 == 0) ? (N / 2 - 1) : (N / 2);
    size_t pos2 = N / 2;
    int val1 = -1, val2 = -1;
    size_t acumulado = 0;

    for (int v = 0; v < RANGO_MAX; ++v) {
        acumulado += histograma_global[v];
        if (val1 == -1 && acumulado > pos1) {
            val1 = v;
        }
        if (val2 == -1 && acumulado > pos2) {
            val2 = v;
            break;
        }
    }
    mediana = (static_cast<double>(val1) + static_cast<double>(val2)) / 2.0;

    // Obtener todas las Modas con la frecuencia maxima
    vector<int> modas;
    for (int v = 0; v < RANGO_MAX; ++v) {
        if (histograma_global[v] == max_frecuencia) {
            modas.push_back(v);
        }
    }

    double fin = omp_get_wtime();
    // =========================================================================
    // FIN DE MEDICION DE TIEMPO
    // =========================================================================

    double duracion = fin - inicio;

    // Impresion de resultados (fuera del tiempo medido)
    cout << fixed << setprecision(4);
    cout << "\n================ RESULTADOS (OPENMP) ====================" << endl;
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
    cout << "Tiempo de procesamiento: " << duracion << " segundos" << endl;
    cout << "=========================================================" << endl;

    return 0;
}