# Estadísticas Descriptivas en 4 Paradigmas de Programación Paralela

Proyecto que calcula 10 medidas estadísticas descriptivas sobre un conjunto de **10,000,050** números enteros en el rango `[0, 1,000,000]` utilizando exactamente los mismos datos de entrada en cuatro paradigmas:
1. **Secuencial** (C++ en Visual Studio)
2. **Memoria Compartida** (OpenMP en Visual Studio)
3. **Memoria Distribuida 100% en Red** (MS-MPI sobre 4 Máquinas Virtuales Windows 10 en VirtualBox)
4. **GPU** (CUDA C++ en Google Colab)

> **Nota sobre medición de tiempos:** Todos los programas cronometran únicamente la fase de procesamiento (y comunicación en red en MPI), excluyendo la lectura desde disco y la impresión en pantalla.

---

## Estructura del Repositorio

```text
Estadisticas-Paralelas/
├── 00_Generador/       # Generador paralelo (OpenMP) con semilla fija para crear datos.txt
├── 01_Secuencial/      # Implementación base secuencial en C++
├── 02_OpenMP/          # Implementación paralela en memoria compartida
├── 03_MPI/             # Implementación distribuida 100% en red (MS-MPI)
├── 04_CUDA/            # Implementación paralela en GPU para Google Colab
├── .gitignore          # Excluye datos.txt (~80 MB) y binarios compilados
└── README.md           # Esta guía de instalación y ejecución
```

---

## Paso 0: Clonar el Repositorio y Generar `datos.txt` (Obligatorio primero)

El archivo `datos.txt` no se incluye en el repositorio por su tamaño (~80 MB). Gracias a que el generador usa semillas deterministas, al ejecutarlo obtendrás **exactamente los mismos 10,000,050 números** que todo el equipo.

1. Clona el repositorio en tu equipo:
   ```bash
   git clone [https://github.com/TU_USUARIO/Estadisticas-Paralelas.git](https://github.com/TU_USUARIO/Estadisticas-Paralelas.git)
   cd Estadisticas-Paralelas
   ```
2. Abre `00_Generador\GeneradorDatos.sln` en **Microsoft Visual Studio**.
3. En la barra superior, selecciona la configuración **`Release`** y plataforma **`x64`**.
4. Compila y ejecuta con **`Ctrl + F5`**.
5. Verifica que se haya creado `datos.txt` en la carpeta raíz (`Estadisticas-Paralelas\datos.txt`) y que los primeros 5 números coincidan con los del equipo.

---

## Paso 1: Ejecutar Versión Secuencial

1. Abre `01_Secuencial\EstadisticasSecuencial.sln` en Visual Studio.
2. Asegúrate de seleccionar **`Release`** y **`x64`** en la barra superior.
3. Presiona **`Ctrl + F5`**. El programa buscará automáticamente `datos.txt` en la carpeta raíz y mostrará los resultados junto con el tiempo base de referencia.

---

## Paso 2: Ejecutar Versión OpenMP (Memoria Compartida)

El programa detecta automáticamente los núcleos lógicos del procesador y asigna `max(4, núcleos_detectados)` hilos, además de imprimir las características de hardware del equipo.

1. Abre `02_OpenMP\EstadisticasOpenMP.sln` en Visual Studio.
2. Verifica que en **Proyecto -> Propiedades -> C/C++ -> Lenguaje -> Compatibilidad con OpenMP** esté marcado como **Sí (`/openmp`)**.
3. Selecciona **`Release`** y **`x64`** en la barra superior.
4. Presiona **`Ctrl + F5`** y verifica que los resultados estadísticos sean idénticos a la versión Secuencial.

---

## Paso 3: Ejecutar Versión MPI (100% Red en 4 Máquinas Virtuales Windows 10)

Esta versión utiliza un esquema Maestro-Trabajador (`MPI_Scatterv`, `MPI_Allreduce` y `MPI_Reduce`). **Únicamente el Nodo 0 lee `datos.txt`** y envía los segmentos del arreglo a los demás nodos a través de la red.

### 3.1 Requisitos previos de software
Descarga **Microsoft MPI (MS-MPI v10.1.3 o superior)** desde el sitio oficial de Microsoft:
* `msmpisetup.exe` (Runtime — instalar en tu PC y en las **4 VMs**).
* `msmpisdk.msi` (SDK — instalar solo en la PC donde compilas con Visual Studio).

### 3.2 Compilar el ejecutable en Visual Studio
1. Abre `03_MPI\EstadisticasMPI.sln` en Visual Studio.
2. Selecciona **`Release`** y **`x64`**.
3. Presiona **`Ctrl + Shift + B`** para compilar. El ejecutable quedará en `03_MPI\x64\Release\EstadisticasMPI.exe`.

### 3.3 Configuración de Red y Sistema en VirtualBox (4 VMs Windows 10)

#### A. Red Interna e IPs Fijas
1. Apaga las 4 máquinas virtuales. En VirtualBox, abre **Configuración -> Red -> Adaptador 1** en cada VM y selecciona:
   * **Conectado a:** `Red interna`
   * **Nombre:** `ClusterMPI` (debe ser idéntico en las 4 VMs).
2. Enciende las 4 VMs. En cada una ve a **Panel de control -> Centro de redes y recursos compartidos -> Cambiar configuración del adaptador -> Ethernet -> Propiedades -> Protocolo de Internet versión 4 (TCP/IPv4)** y configura:
   * **VM1 (Nodo Maestro):** IP `192.168.50.1` | Máscara `255.255.255.0`
   * **VM2 (Nodo 2):** IP `192.168.50.2` | Máscara `255.255.255.0`
   * **VM3 (Nodo 3):** IP `192.168.50.3` | Máscara `255.255.255.0`
   * **VM4 (Nodo 4):** IP `192.168.50.4` | Máscara `255.255.255.0`
3. **Desactivar Firewall:** En las 4 VMs, abre **Firewall de Windows Defender -> Activar o desactivar Firewall** y desactívalo para redes privadas y públicas (evita que bloquee los puertos TCP dinámicos de MPI).

#### C. Distribución de Archivos
1. Instala `msmpisetup.exe` en las 4 VMs.
2. Crea la carpeta `C:\MPI` en las **4 VMs**.
   ```cmd
   ping 192.168.50.2
   ping 192.168.50.3
   ping 192.168.50.4
   ```

### 3.4 Ejecución del Clúster en Red
1. **En las 4 VMs**, abre **CMD como Administrador** e inicia el demonio de escucha de MS-MPI:
   ```cmd
   "C:\Program Files\Microsoft MPI\Bin\smpd.exe" -d
   ```
   *(Deja estas ventanas abiertas en las 4 máquinas).*

2. **En la VM1 (`192.168.50.1`)**, abre una nueva ventana de **CMD** y ejecuta:
   ```cmd
   cd C:\MPI
   "C:\Program Files\Microsoft MPI\Bin\mpiexec.exe" -hosts 4 192.168.50.1 192.168.50.2 192.168.50.3 192.168.50.4 C:\MPI\EstadisticasMPI.exe
   ```
3. La primera vez te pedirá el usuario y contraseña de Windows de las VMs (escríbelos y guarda credenciales con `y`). Verás conectarse a `NODO1`, `NODO2`, `NODO3` y `NODO4` por red y mostrar los resultados.

---

## Paso 4: Ejecutar Versión CUDA (GPU en Google Colab)

1. Abre [Google Colab](https://colab.research.google.com/) y crea un nuevo cuaderno.
2. Ve a **Entorno de ejecución -> Cambiar tipo de entorno de ejecución** y selecciona **GPU T4** (o cualquier GPU disponible).
3. Sube tu archivo `datos.txt` al panel de archivos izquierdo de Colab (o móntalo desde Google Drive).
4. Copia el código fuente de `04_CUDA/` en una celda con `%%writefile estadisticas_cuda.cu`, compila con `nvcc -O3 estadisticas_cuda.cu -o estadisticas_cuda` y ejecuta con `./estadisticas_cuda`.3. Copia `EstadisticasMPI.exe` dentro de `C:\MPI\` en las **4 VMs**.
4. Copia `datos.txt` dentro de `C:\MPI\` **ÚNICAMENTE en la VM1 (`192.168.50.1`)**.
5. Desde **CMD** en la VM1, verifica conexión con:
#### B. Credenciales, Nombres de Equipo y Firewall (CRÍTICO)
1. **Mismo usuario y contraseña en las 4 VMs:** MS-MPI autentica los procesos remotos usando las credenciales de Windows. Las 4 VMs deben tener **exactamente el mismo nombre de usuario y contraseña** (la contraseña **no** puede estar en blanco).
2. **Nombres de equipo distintos:** En **Configuración -> Sistema -> Acerca de -> Cambiar el nombre de este equipo**, nombra las máquinas como `NODO1`, `NODO2`, `NODO3` y `NODO4` (reinicia para aplicar).

