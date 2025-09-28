import { Component } from '@angular/core';
import { HttpClient } from '@angular/common/http';

@Component({
    selector: 'app-root',
    templateUrl: './app.component.html',
    styleUrls: ['./app.component.css']
})
export class AppComponent {
    feedbackText: string = '';
    result: any;

    constructor(private http: HttpClient) { }

    submitFeedback(model: string) {
        this.http.post(`http://localhost:8080/predict?model=${model}`, { text: this.feedbackText })
            .subscribe(res => this.result = res, err => console.error(err));
    }
}
