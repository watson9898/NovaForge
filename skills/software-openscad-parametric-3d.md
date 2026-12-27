# OpenSCAD: Modelagem Paramétrica CSG e Exportação Headless (.STL)

Guia técnico para modelagem CAD programática baseada em CSG (*Constructive Solid Geometry*) com **OpenSCAD** (`C:\Program Files\OpenSCAD\openscad.exe`) e exportação determinística para impressão 3D.

## 1. Ambiente Local e Execução CLI Headless
- **Exemplo de caminho**: `C:\Program Files\OpenSCAD\openscad.exe`.
- **Exportação `.STL` sem Interface Gráfica**:
  ```powershell
  & "C:\Program Files\OpenSCAD\openscad.exe" -o build\peca.stl --export-format binstl model.scad
  ```
- **Injeção de Parâmetros via CLI (`-D`) e Preview `.PNG`**:
  ```powershell
  & "C:\Program Files\OpenSCAD\openscad.exe" -D "espessura=4.0" -D "furo_d=5.4" -o out.stl model.scad
  & "C:\Program Files\OpenSCAD\openscad.exe" --render --imgsize=1280,720 -o preview.png model.scad
  ```
- Use sempre `.STL` binário (`binstl`) para arquivos menores e leitura rápida no Bambu Studio.

## 2. Primitivas 2D/3D e Operações Booleanas CSG
- **Primitivas 3D**: `cube([x, y, z], center=true)`, `cylinder(h=10, d=8, center=false)`, `cylinder(h=10, d1=12, d2=6)` (cone/chanfro), `sphere(d=10)`.
- **Primitivas 2D**: `square([w, h], center=true)`, `circle(d=10)`, `polygon(points=[[0,0],[10,0],[5,8]])`.
- **Operações CSG**:
  - `union() { ... }`: funde múltiplos sólidos em um único volume contínuo.
  - `difference() { base(); corte1(); corte2(); }`: subtrai todos os filhos a partir do segundo do primeiro filho.
  - `intersection() { a(); b(); }`: mantém apenas o volume comum aos filhos.
- **Transformações**: `translate([x,y,z])`, `rotate([rx,ry,rz])`, `scale([sx,sy,sz])`, `mirror([nx,ny,nz])`.

## 3. Extrusões e Envoltórias (`linear_extrude`, `rotate_extrude`, `hull`, `minkowski`)
- **`linear_extrude(height=12, center=false, twist=0, scale=1)`**: eleva perfis 2D para sólidos 3D (suporta rotação helicoidal com `twist` e conicidade com `scale`).
- **`rotate_extrude(angle=360, convexity=10)`**: revoluciona um perfil 2D localizado estritamente no semiplano $x \ge 0$ ao redor do eixo $Z$ (polias, anéis, flanges).
- **`hull() { ... }`**: cria o fecho convexo envolvendo dois ou mais objetos — forma mais rápida e leve de gerar cantos arredondados e transições suaves.
- **`minkowski() { base(); esfera_ou_cilindro(); }`**: soma vetorial de geometrias para *fillets* 3D gerais; **atenção**: custo computacional alto ($O(N \cdot M)$). Prefira `hull()` ou `offset(r=...)` em 2D antes de `linear_extrude()`.

## 4. Resolução (`$fn`), Folgas FDM e Prevenção de Geometria Não-Manifold
- **Controle de Discretização**:
  - `$fn` fixa o número de segmentos em arcos/cilindros. Para protótipo rápido na tela use `$preview ? 24 : 64`; para furos de precisão e encaixes em produção use `$fn = 64` ou `96` (ou deixe `$fn = 0` com `$fa = 6; $fs = 0.4;`).
- **Tolerâncias para Impressão 3D FDM (Bico 0.4 mm)**:
  - Folga deslizante / encaixe fácil: **`+0.30 a +0.40 mm`** no diâmetro/largura.
  - Encaixe justo (*press-fit*): **`+0.15 a +0.20 mm`**.
  - Furo para parafuso M3/M4/M5: somar `+0.3` a `+0.4 mm` ao diâmetro nominal (`d_nominal + folga`).
  - Porcas sextavadas embutidas (*nut trap*): `cylinder(h=esp_porca + 0.3, d=diam_entre_faces / cos(30) + 0.3, $fn=6)`.
- **Evitar Erros Não-Manifold e *Z-Fighting***:
  - Nunca deixe faces coplanares em `difference()`! Sempre estenda o sólido de corte por `eps = 0.02` além das faces externa e interna (`translate([0,0,-eps]) cylinder(h=esp + 2*eps, ...)`).
  - Evite objetos tocando-se apenas por uma aresta ou vértice zero-espessura; mantenha sobreposição mínima de `0.01 mm` em `union()`.
  - Use `assert(esp >= 1.6, "Parede fina demais para bico 0.4 mm");` para validar parâmetros antes da geração.

## 5. Exemplo Paramétrico Completo Pronto para Impressão 3D
```scad
// Suporte paramétrico com cantos arredondados, chanfro na base e furos passantes
$fn = $preview ? 32 : 72;
eps = 0.02;

comp = 60; larg = 36; esp = 6; raio_canto = 5;
d_parafuso = 4.0; folga_fdm = 0.35; // M4 passante

assert(comp > 2 * raio_canto && esp >= 1.6, "Dimensões inválidas para FDM");

module placa_arredondada(l, w, h, r) {
    linear_extrude(height = h)
        offset(r = r)
            square([l - 2*r, w - 2*r], center = true);
}

difference() {
    placa_arredondada(comp, larg, esp, raio_canto);
    for (sx = [-1, 1]) {
        translate([sx * (comp/2 - 10), 0, -eps])
            cylinder(h = esp + 2*eps, d = d_parafuso + folga_fdm);
        // Rebaixo cônico para cabeça escareada sem suporte
        translate([sx * (comp/2 - 10), 0, esp - 2.2])
            cylinder(h = 2.2 + eps, d1 = d_parafuso + folga_fdm, d2 = 8.4);
    }
}
```
- **Fluxo de Validação**: renderizar com F6 (CGAL/Manifold) ou via CLI (`openscad.exe -o out.stl --export-format binstl model.scad`) garantindo saída sem avisos de *non-manifold* antes de abrir no Bambu Studio.
- **Depuração Visual Rápida**: use os modificadores `#` (destaque translúcido vermelho em subtrações), `%` (referência transparente) e `!` (isolar subárvore) no editor do OpenSCAD para inspecionar interferências CSG antes de exportar.
- **Importação de Malhas Externas**: `import("base.stl", convexity=10);` permite adaptar peças existentes com furos ou suportes paramétricos, sempre conferindo `convexity` para evitar artefatos de preview.
