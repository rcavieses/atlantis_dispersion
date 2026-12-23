# atlantis_dispersion

**Español** | [English](README.en.md)

Dispersión de larvas con [Parcels](https://github.com/Parcels-code/Parcels) (v4) sobre las salidas del modelo oceánico [CROCO](https://www.croco-ocean.org/), resumida como **matrices de conectividad entre las cajas** de un modelo ecosistémico [ATLANTIS](https://github.com/Atlantis-Ecosystem-Model).

**Autor:** Ricardo Cavieses.

## Estado

**En desarrollo.** El seguimiento de partículas, el comportamiento larval, el asentamiento y las matrices de conectividad funcionan y tienen pruebas. Faltan los parámetros reales de cada grupo funcional y decidir cómo entra la conectividad en los parámetros de reclutamiento de ATLANTIS (ver "Decisiones pendientes").

| Módulo | Qué hace |
|---|---|
| `croco.py` | Abre los archivos mensuales de CROCO, calcula la profundidad de los niveles (`Vtransform` 1 y 2), arma el dataset SGRID que lee Parcels y el `FieldSet` |
| `bgm.py` | Lee las cajas del BGM y dice en qué caja cae cada punto |
| `release.py` | Fechas y puntos de liberación por caja y grupo |
| `behaviour.py` | Kernels de Parcels: desarrollo, nado vertical, advección vertical, difusión y bordes |
| `simulate.py` | Corre un grupo y un año de liberaciones y escribe las trayectorias |
| `connectivity.py` | Asentamiento, matrices de conectividad y distribución de reclutas por caja |
| `cli.py` | `atlantis-dispersion {liberaciones,run,conectividad} CONFIG` |

## Instalación

Parcels v4 necesita Python ≥ 3.11. Con [uv](https://docs.astral.sh/uv/):

```
uv venv --python 3.12 ~/.virtualenvs/atlantis_dispersion
VIRTUAL_ENV=~/.virtualenvs/atlantis_dispersion uv pip install -e ".[dev]"
```

Pruebas (datos sintéticos, unos 10 s): `python -m pytest`. Una sola: `python -m pytest tests/test_units.py::test_settle_and_connectivity`.

## Uso

Todo lo que depende de la región (rutas, cajas, grupos funcionales) va en un archivo YAML; ver [examples/ejemplo.yaml](examples/ejemplo.yaml).

```
atlantis-dispersion liberaciones CONFIG.yaml          # cuántas partículas se liberarían, sin correr
atlantis-dispersion run CONFIG.yaml --jobs 4          # seguimiento de todos los grupos y años
atlantis-dispersion run CONFIG.yaml --group sardina --year 2021
atlantis-dispersion conectividad CONFIG.yaml          # asentamiento y matrices
```

`run` se salta los grupos y años que ya tienen salida (`--force` los repite). Cada archivo se escribe con un nombre temporal y se renombra al final, así que un archivo que existe está completo.

### Salidas

Bajo el directorio `output` de la configuración:

- `liberaciones/<grupo>/<año>.parquet`: una fila por partícula (id, fecha, caja de origen, posición y profundidad de liberación).
- `trayectorias/<grupo>/<año>.parquet`: salida de Parcels cada `output_hours` (`t`, `x` = longitud, `y` = latitud, `z` = profundidad, `particle_id`, `age`, `temp`, `degree_days`). Se lee con `parcels.read_particlefile` o con `polars`.
- `conectividad/<grupo>.nc`: `connectivity(release, source, dest)`, la probabilidad de que una larva liberada en la caja `source` sobreviva y se asiente en `dest`, por mes de liberación; además `settled`, `n_settled` y `released`.
- `conectividad/<grupo>_asentamiento.parquet`: una fila por larva con su caja, fecha y edad de asentamiento y su peso de supervivencia.

## Método

### Hidrodinámica

Se usan los archivos promedio de CROCO (`avg`): los instantáneos cada 12 h submuestrean la marea, y M2 aparecería como una oscilación espuria de unos 15 días. Un promedio de 12 h quita casi toda la marea semidiurna, pero deja parte de la diurna (K1, O1).

CROCO usa una malla C de Arakawa: los trazadores y `w` en los puntos rho, `u` en las caras oeste y este de cada celda, y `v` en las caras sur y norte. El interpolador de malla C de Parcels (`CGrid_Velocity`) espera que los nodos de la malla sean las esquinas de las celdas, que en CROCO son los puntos psi. Por eso el dataset SGRID se arma con los puntos psi como nodos y los rho como caras (`padding: both`), la convención SGRID de ROMS y CROCO. Con esto, la velocidad que interpola Parcels en el centro de cada celda es el promedio de sus dos caras: en la malla del Golfo de California, la diferencia es de 1e-9 m/s. La función `parcels.convert.croco_to_sgrid` de Parcels 4.0.4 usa los puntos rho como nodos, y la velocidad que da en el punto rho *i* es la de su cara este: un corrimiento de media celda (lo verifica `tests/test_parcels.py::test_cgrid_velocity_at_cell_centre` con nuestra construcción; con `croco_to_sgrid` la misma prueba falla).

En la vertical, Parcels ve la profundidad positiva hacia abajo y el índice 0 en la superficie, al revés que CROCO. La profundidad de los niveles w se calcula en cada punto rho y cada registro a partir de `zeta`, `h`, `hc` y `Cs_w`. Cada celda usa su propia columna (`XVerticalCoordinateConstant`), y los trazadores son constantes dentro de cada celda (`CGrid_Tracer`).

Los archivos `avg` traen `w`, la velocidad vertical verdadera, en los niveles rho. Se pasa a los niveles w con el promedio de los dos niveles rho vecinos. En el fondo `w` vale 0 y en la superficie toma el valor del nivel rho más alto. La advección vertical es un paso de Euler con esa `w`; la horizontal, Runge-Kutta de orden 2 (`AdvectionRK2`).

### Liberación

Cada grupo libera larvas cada `release_every_days` días de los meses de desove, contados desde el 1 de enero. En cada fecha, cada caja donde el grupo desova recibe `particles_per_box` partículas, repartidas al azar y de forma uniforme en la parte de la caja donde el modelo tiene agua (punto rho más cercano con agua y más profundo que la profundidad de liberación). Las islas (`botz = 0`) y las cajas de borde no desovan. La profundidad de liberación es uniforme en el rango del grupo, recortada en el fondo local. La semilla depende solo de `seed`, el grupo y el año, así que una corrida se puede repetir exactamente.

### Comportamiento y bordes

Los kernels, en este orden:

1. `develop`: suma la edad, muestrea la temperatura y acumula grados-día por encima de `degree_days_base`.
2. `swim` (solo si el grupo tiene `stages`): cada estadio tiene un rango de profundidad preferido de día y otro de noche. La larva nada hacia ese rango, a lo más a `swim_speed`. El día y la noche se definen por la elevación del sol en la posición y la hora de la larva. Con los dos rangos iguales no hay migración diaria; con rangos distintos por estadio hay migración ontogénica.
3. `AdvectionRK2`: advección horizontal.
4. `vertical_advection`: velocidad vertical del modelo.
5. `diffuse`: paseo aleatorio con difusividad horizontal `kh` y vertical `kz` constantes.
6. `boundaries`:
   - las larvas que pasan `max_age_days` mueren;
   - las partículas a menos de 0.05° del borde del dominio salen por el borde abierto y se eliminan;
   - un paso que terminaría en tierra se intenta de nuevo sin su parte difusiva y, si aun así termina en tierra, se cancela. Así la difusión no frena la advección junto a la costa;
   - la profundidad se refleja en la superficie libre y en el fondo de la columna del modelo, con los márgenes `surface_margin` y `bottom_margin`. Recortarla acumularía partículas en esos límites cuando hay difusión vertical;
   - si Parcels no pudo muestrear el campo, el paso horizontal se reemplaza por un empujón al azar de cerca de 1 m. Esto pasa cuando el punto medio de RK2 cae bajo el fondo de una celda vecina menos profunda, o cuando la partícula queda justo sobre el borde de una celda, donde la búsqueda de Parcels falla.

La celda de tierra y la profundidad del fondo se buscan con el punto rho más cercano, sin búsqueda vertical. El muestreo de Parcels devuelve 0 cuando la profundidad pedida queda fuera de la columna, y eso escondería la tierra.

### Asentamiento y mortalidad

El asentamiento se decide después del seguimiento, con los registros de las trayectorias, así que su resolución temporal es `output_hours`. Una larva se asienta en el primer registro en que cumple dos condiciones:

- es competente: tiene una edad entre `min_age_days` y `max_age_days` y, si el grupo lo define, al menos `min_degree_days`;
- está en una caja donde su grupo puede asentarse (`settlement_boxes` y/o `settlement_box_depth`; nunca islas ni cajas de borde).

La mortalidad no elimina partículas: cada larva asentada lleva el peso `exp(-mortality_per_day × edad)`, su probabilidad de sobrevivir hasta el asentamiento. Así, la misma corrida sirve para distintas mortalidades.

### Conectividad

`C[s, d]` es la suma de los pesos de las larvas liberadas en `s` que se asentaron en `d`, dividida por las liberadas en `s`. Se calcula por mes de liberación. La suma de cada fila es la fracción de larvas de `s` que sobrevive y se asienta. Las que salen del dominio, no encuentran hábitat o mueren por edad no entran en la matriz.

`recruit_distribution(C, spawners)` da la fracción de reclutas que llega a cada caja, dada la producción de larvas de cada caja de origen (por ejemplo, la biomasa reproductora). Es una forma de pasar la conectividad a una distribución horizontal de reclutas de ATLANTIS.

## Rendimiento

En el Golfo de California (malla de 301 × 439 × 32, archivos `avg` mensuales de unos 6 GB), con pasos de 30 min, el costo es de unos 60 µs por partícula y paso en una máquina de 8 núcleos: 4800 larvas seguidas 28 días tardan unos 6 min. Cada proceso usa unos 7 GB de memoria. La mayor parte del tiempo es la búsqueda vertical de Parcels en la columna de profundidad, que cambia con el tiempo. `--jobs N` corre N combinaciones de grupo y año en paralelo.

## Decisiones pendientes

- **Grupos funcionales y sus parámetros.** Falta definir qué grupos de ATLANTIS tienen fase larval dispersiva y, para cada uno: temporada de desove, duración larval, competencia, profundidades por estadio, velocidad de nado y mortalidad. El código solo trae ejemplos.
- **Cómo entra la conectividad en ATLANTIS.** Por ejemplo, la distribución horizontal de reclutas a partir de la matriz y la biomasa reproductora por caja, o una matriz por estación. Falta decidir qué parámetros del `.prm` de biología se escriben y con qué promedio (meses, años).
- **Difusión.** `kh` y `kz` son constantes. Falta elegir sus valores para una malla de unos 3 km, o usar la difusividad vertical del modelo (`AKt`).
- **Resolución temporal de la hidrodinámica.** Con promedios de 12 h quedan la marea diurna residual y los procesos de menos de un día; falta evaluar si conviene promediar a 24 h.
- **Cajas de borde y salida del dominio.** Por ahora las larvas que llegan a una caja de borde o salen del dominio se cuentan como perdidas.
- **Mortalidad y desarrollo dependientes de la temperatura.** La temperatura y los grados-día ya se guardan en cada trayectoria, pero la mortalidad es constante.

## Cambios

- **2026-12-23**: reflexión vertical en la superficie y el fondo (con difusión vertical, recortar acumulaba partículas en los límites; lo prueba `test_vertical_diffusion_stays_well_mixed`); un paso hacia tierra se reintenta sin su parte difusiva antes de cancelarlo.
- **2026-12-09**: primera versión con Parcels 4.0.4: lector CROCO con nodos psi, liberación por caja, comportamiento vertical por estadio con migración diaria, bordes, asentamiento a posteriori, mortalidad como peso y matrices de conectividad. Probada con una corrida corta sobre la serie CROCO del Golfo de California (enero de 2020).

## Licencia

GPL-3.0 (ver [LICENSE](LICENSE)). Parcels se distribuye con licencia MIT.
