#include <iostream>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <string>
#include <mpi.h>

using namespace std;

int main(int argc, char** argv) {
    // Inicializar el entorno MPI
    MPI_Init(&argc, &argv);

    int rank, num_procs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &num_procs);

    // Obtener el nombre de la maquina (nodo) para demostrar en video que corre en 4 nodos distintos
    char nombre_nodo[MPI_MAX_PROCESSOR_NAME];
    int len_nombre;
    MPI_Get_processor_name(nombre_nodo, &len_nombre);

    // Imprimir identificacion de cada nodo conectado al cluster
    cout << "[Nodo conectado] Rank " << rank << " de " << num_procs
        << " ejecutandose en el equipo: " << nombre_nodo << endl;
    MPI_Barrier(MPI_COMM_WORLD);

    if (num_procs < 4) {
        if (rank == 0) {
            cerr << "ADVERTENCIA: La rubrica exige ejecutar en 4 o mas nodos (actualmente: " << num_procs << ")." << endl;
        }
    }

    vector<int> datos_globales;
    long long N_total = 0;

    // SOLO el nodo maestro (rank 0) lee el archivo desde disco (fuera del tiempo medido)
    if (rank == 0) {
        datos_globales.reserve(10000100);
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
            cerr << "Error en Nodo Maestro: No se pudo encontrar 'datos.txt'." << endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
            return 1;
        }

        cout << "\n[Rank 0 - " << nombre_nodo << "] Leyendo archivo desde: " << ruta_encontrada << " ..." << endl;
        char* buffer = new char[8 * 1024 * 1024];
        setvbuf(archivo, buffer, _IOFBF, 8 * 1024 * 1024);

        int valor;
        while (fscanf_s(archivo, "%d", &valor) == 1) {
            datos_globales.push_back(valor);
        }

        fclose(archivo);
        delete[] buffer;

        N_total = static_cast<long long>(datos_globales.size());
        if (N_total == 0) {
            cerr << "El archivo esta vacio." << endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
            return 1;
        }
        cout << "[Rank 0] Lectura completada (" << N_total << " elementos). Distribuyendo por red..." << endl;
    }

    // Sincronizar todos los nodos antes de iniciar el cronometro
    MPI_Barrier(MPI_COMM_WORLD);

    // =========================================================================
    // INICIO DE MEDICION DE TIEMPO (SOLO PROCESAMIENTO Y COMUNICACION EN RED)
    // =========================================================================
    double inicio = MPI_Wtime();

    // 1. Difundir el tamano total N a todos los nodos por la red
    MPI_Bcast(&N_total, 1, MPI_LONG_LONG, 0, MPI_COMM_WORLD);

    // Calcular cuantos elementos le tocan a cada nodo (maneja divisiones no exactas)
    vector<int> sendcounts(num_procs);
    vector<int> displs(num_procs);
    long long base = N_total / num_procs;
    long long resto = N_total % num_procs;

    int offset = 0;
    for (int i = 0; i < num_procs; ++i) {
        sendcounts[i] = static_cast<int>(base + (i < resto ? 1 : 0));
        displs[i] = offset;
        offset += sendcounts[i];
    }

    int N_local = sendcounts[rank];
    vector<int> datos_locales(N_local);

    // 2. Repartir el arreglo desde el Nodo 0 hacia todos los nodos a traves de la RED
    MPI_Scatterv(
        rank == 0 ? datos_globales.data() : nullptr,
        sendcounts.data(),
        displs.data(),
        MPI_INT,
        datos_locales.data(),
        N_local,
        MPI_INT,
        0,
        MPI_COMM_WORLD
    );

    // 3. Calculos estadisticos locales en cada nodo
    double suma_local = 0.0;
    int min_local = datos_locales[0];
    int max_local = datos_locales[0];
    double suma_inv_local = 0.0;
    double suma_log_local = 0.0;
    int ceros_local = 0;

    for (int i = 0; i < N_local; ++i) {
        int x = datos_locales[i];
        suma_local += x;

        if (x < min_local) min_local = x;
        if (x > max_local) max_local = x;

        if (x == 0) {
            ceros_local++;
        }
        else {
            suma_inv_local += 1.0 / static_cast<double>(x);
            suma_log_local += log(static_cast<double>(x));
        }
    }

    // Reducir sumas, minimos y maximos por la red
    double suma_global = 0.0;
    int min_global = 0;
    int max_global = 0;
    double suma_inv_global = 0.0;
    double suma_log_global = 0.0;
    int ceros_global = 0;

    // Usamos Allreduce para suma_global porque todos los nodos necesitan la media para la varianza
    MPI_Allreduce(&suma_local, &suma_global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Reduce(&min_local, &min_global, 1, MPI_INT, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&max_local, &max_global, 1, MPI_INT, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&suma_inv_local, &suma_inv_global, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&suma_log_local, &suma_log_global, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&ceros_local, &ceros_global, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

    double media = suma_global / static_cast<double>(N_total);

    // 4. Calculo distribuido de la Varianza
    double suma_diff_cuad_local = 0.0;
    for (int i = 0; i < N_local; ++i) {
        double diff = static_cast<double>(datos_locales[i]) - media;
        suma_diff_cuad_local += diff * diff;
    }

    double suma_diff_cuad_global = 0.0;
    MPI_Reduce(&suma_diff_cuad_local, &suma_diff_cuad_global, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    // 5. Histograma distribuido por red para Mediana y Moda(s)
    const int RANGO_MAX = 1000001;
    vector<int> hist_local(RANGO_MAX, 0);
    for (int i = 0; i < N_local; ++i) {
        hist_local[datos_locales[i]]++;
    }

    vector<int> hist_global;
    if (rank == 0) {
        hist_global.resize(RANGO_MAX, 0);
    }

    // Sumar los histogramas de todos los nodos hacia el Nodo 0 por red
    MPI_Reduce(hist_local.data(), rank == 0 ? hist_global.data() : nullptr, RANGO_MAX, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

    // 6. Calculos finales en el Nodo 0
    double varianza = 0.0;
    double desviacion_estandar = 0.0;
    double coef_variacion = 0.0;
    double media_armonica = 0.0;
    double media_geometrica = 0.0;
    double mediana = 0.0;
    int max_frecuencia = 0;
    vector<int> modas;
    bool contiene_cero = (ceros_global > 0);

    if (rank == 0) {
        varianza = suma_diff_cuad_global / static_cast<double>(N_total);
        desviacion_estandar = sqrt(varianza);
        coef_variacion = (desviacion_estandar / media) * 100.0;

        media_armonica = contiene_cero ? 0.0 : (static_cast<double>(N_total) / suma_inv_global);
        media_geometrica = contiene_cero ? 0.0 : exp(suma_log_global / static_cast<double>(N_total));

        // Mediana
        long long pos1 = (N_total % 2 == 0) ? (N_total / 2 - 1) : (N_total / 2);
        long long pos2 = N_total / 2;
        int val1 = -1, val2 = -1;
        long long acumulado = 0;

        for (int v = 0; v < RANGO_MAX; ++v) {
            acumulado += hist_global[v];
            if (val1 == -1 && acumulado > pos1) val1 = v;
            if (val2 == -1 && acumulado > pos2) {
                val2 = v;
                break;
            }
        }
        mediana = (static_cast<double>(val1) + static_cast<double>(val2)) / 2.0;

        // Moda(s)
        for (int v = 0; v < RANGO_MAX; ++v) {
            if (hist_global[v] > max_frecuencia) {
                max_frecuencia = hist_global[v];
                modas.clear();
                modas.push_back(v);
            }
            else if (hist_global[v] == max_frecuencia) {
                modas.push_back(v);
            }
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double fin = MPI_Wtime();
    // =========================================================================
    // FIN DE MEDICION DE TIEMPO
    // =========================================================================

    if (rank == 0) {
        double duracion = fin - inicio;
        cout << fixed << setprecision(4);
        cout << "\n================ RESULTADOS (MPI EN RED) ================" << endl;
        cout << "Nodos utilizados:        " << num_procs << endl;
        cout << "Cantidad de datos (N):   " << N_total << endl;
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
        cout << "Valor maximo:            " << max_global << endl;
        cout << "Valor minimo:            " << min_global << endl;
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
    }

    MPI_Finalize();
    return 0;
}