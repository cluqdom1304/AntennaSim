//! Polar plot of a principal-plane cut, drawn with egui's painter.
//!
//! The angle is measured from the beam maximum (0° at the top, positive clockwise) and the
//! radius is the directivity in dBi over a fixed dynamic range below the maximum, with a
//! ring every 10 dB and a dashed ring at −3 dB.

use eframe::egui::{self, Align2, Color32, FontId, Pos2, Sense, Shape, Stroke, Vec2};

use crate::mesh::level_radius;
use crate::model::{PlaneStats, PolarCut, fmt3};

/// Everything a polar plot shows.
#[derive(Debug)]
pub struct PolarPlot<'a> {
    pub title: &'a str,
    pub cut: &'a PolarCut,
    pub stats: PlaneStats,
    /// Maximum directivity, dBi (outer ring).
    pub max_dbi: f64,
    /// Dynamic range shown, dB.
    pub range_db: f32,
    pub color: Color32,
    /// Draw dimmed (the data is from an older parameter set).
    pub stale: bool,
}

impl PolarPlot<'_> {
    pub fn show(self, ui: &mut egui::Ui, size: f32) {
        let (rect, response) = ui.allocate_exact_size(Vec2::splat(size), Sense::hover());
        let painter = ui.painter_at(rect);
        let visuals = ui.visuals();
        let grid = visuals.weak_text_color().gamma_multiply(0.5);
        let text = visuals.text_color();
        let font = FontId::proportional(11.0);

        let c = rect.center() + Vec2::new(0.0, 8.0);
        let r_max = 0.5 * size - 26.0;
        let to_screen = |angle: f64, rel_db: f64| {
            let r = r_max * level_radius(rel_db as f32, self.range_db);
            let (s, co) = angle.sin_cos();
            Pos2::new(c.x + r * s as f32, c.y - r * co as f32)
        };

        painter.text(
            rect.left_top() + Vec2::new(4.0, 2.0),
            Align2::LEFT_TOP,
            self.title,
            FontId::proportional(13.0),
            self.color,
        );
        let width = if self.stats.flat {
            "omnidirectional".to_owned()
        } else {
            format!("HPBW {}°", fmt3(self.stats.hpbw_deg))
        };
        painter.text(
            rect.right_top() + Vec2::new(-4.0, 2.0),
            Align2::RIGHT_TOP,
            width,
            font.clone(),
            text,
        );

        // Level rings every 10 dB, labelled in dBi.
        let mut level = 0.0;
        while level <= f64::from(self.range_db) + 1e-9 {
            let r = r_max * level_radius(-level as f32, self.range_db);
            painter.circle_stroke(c, r, Stroke::new(1.0, grid));
            if r > 4.0 {
                // Along the 15° direction, clear of the 0° spoke label.
                let (s15, c15) = 15f32.to_radians().sin_cos();
                painter.text(
                    c + Vec2::new(s15 * r, -c15 * r),
                    Align2::LEFT_CENTER,
                    format!("{:.1}", self.max_dbi - level),
                    FontId::proportional(9.5),
                    grid.gamma_multiply(1.8),
                );
            }
            level += 10.0;
        }
        let r3 = r_max * level_radius(-3.0, self.range_db);
        painter.extend(Shape::dashed_line(
            &circle_points(c, r3, 120),
            Stroke::new(1.0, Color32::from_rgb(200, 150, 60).gamma_multiply(0.8)),
            4.0,
            4.0,
        ));

        // Spokes every 30°.
        for k in 0..12 {
            let a = f64::from(k) * 30.0;
            let (s, co) = a.to_radians().sin_cos();
            let dir = Vec2::new(s as f32, -co as f32);
            painter.line_segment([c, c + dir * r_max], Stroke::new(1.0, grid));
            let label = if a > 180.0 { a - 360.0 } else { a };
            painter.text(
                c + dir * (r_max + 11.0),
                Align2::CENTER_CENTER,
                format!("{label:.0}°"),
                font.clone(),
                grid.gamma_multiply(1.8),
            );
        }

        // The pattern.
        let color = if self.stale {
            self.color.gamma_multiply(0.35)
        } else {
            self.color
        };
        let mut pts: Vec<Pos2> = self
            .cut
            .samples
            .iter()
            .map(|&(t, dbi)| to_screen(t, dbi - self.max_dbi))
            .collect();
        if let Some(&first) = pts.first() {
            pts.push(first);
        }
        painter.add(Shape::line(pts, Stroke::new(2.0, color)));

        // Read-out of the nearest sample under the pointer.
        if let Some(p) = response.hover_pos() {
            let d = p - c;
            if d.length() <= r_max + 4.0 && !self.cut.samples.is_empty() {
                let angle = f64::from(d.x).atan2(f64::from(-d.y));
                let n = self.cut.samples.len();
                let step = std::f64::consts::TAU / n as f64;
                let start = self.cut.samples[0].0;
                let i = ((angle - start) / step).round().rem_euclid(n as f64) as usize % n;
                let (t, dbi) = self.cut.samples[i];
                let q = to_screen(t, dbi - self.max_dbi);
                painter.line_segment([c, q], Stroke::new(1.0, text.gamma_multiply(0.4)));
                painter.circle_filled(q, 3.5, color);
                painter.text(
                    rect.left_bottom() + Vec2::new(4.0, -2.0),
                    Align2::LEFT_BOTTOM,
                    format!("{:+.1}°  {:.2} dBi", t.to_degrees(), dbi),
                    font,
                    text,
                );
            }
        }
    }
}

fn circle_points(c: Pos2, r: f32, n: usize) -> Vec<Pos2> {
    (0..=n)
        .map(|k| {
            let a = std::f32::consts::TAU * k as f32 / n as f32;
            Pos2::new(c.x + r * a.cos(), c.y + r * a.sin())
        })
        .collect()
}
